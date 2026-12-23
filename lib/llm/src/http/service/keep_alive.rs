// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::error::Protocol;
use super::error_envelope::ErrorEnvelope;
use super::provider_headers::ProviderHeaders;

/// The public API a generation route serves, which fixes its keep-alive and
/// error forms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KeepAliveApi {
    /// OpenAI Chat Completions.
    Chat,
    /// OpenAI Responses.
    Responses,
    /// Anthropic Messages.
    Messages,
}

/// Sends the answer's headers and keep-alives while a generation answer is
/// silent, so a proxy that ends idle requests (Cloudflare, about 125 s) does not
/// cut a long prefill or a long whole answer (requirement R17, the replaced
/// front's `KeepAlive`).
///
/// When the answer has not started [`Self::ENV_SECS`] seconds after the request,
/// a 200 goes out with the `content-type` the request asked for (`stream: true`
/// gives `text/event-stream` and `cache-control: no-cache`), the deployment id
/// and one keep-alive; another follows every interval until the answer starts:
/// a blank line before a whole JSON answer, `: keep-alive` comment on a Chat or
/// Responses stream, `event: ping` on a Messages stream. A stream gets none
/// after the answer starts. An answer that turns out to be an error, or not of
/// the announced kind, is written into the open body in the protocol's form; the
/// usage headers of such late answers are not sent. Off unless the variable
/// holds a positive count.
#[derive(Debug, Clone)]
pub(crate) struct KeepAlive {
    interval: Duration,
    deploy_id: Option<HeaderValue>,
    list_paths: Vec<(String, KeepAliveApi)>,
    body_limit: usize,
}

impl KeepAlive {
    /// Environment name of the silence, in seconds, before a keep-alive; unset or 0 is off.
    pub(crate) const ENV_SECS: &str = "DYN_HTTP_KEEPALIVE_SECS";
    /// A keep-alive before a whole JSON answer.
    const KEEP_JSON: &[u8] = b"\n";
    /// A keep-alive on a Chat or Responses stream.
    const KEEP_SSE: &[u8] = b": keep-alive\n\n";
    /// A keep-alive on a Messages stream.
    const KEEP_PING: &[u8] = b"event: ping\ndata: {\"type\": \"ping\"}\n\n";
    /// Content type of a stream.
    const CONTENT_TYPE_SSE: &str = "text/event-stream";
    /// Content type of a whole answer.
    const CONTENT_TYPE_JSON: &str = "application/json";
    /// `cache-control` of an early stream.
    const CACHE_CONTROL_SSE: &str = "no-cache";
    /// The late error body read at most, in bytes.
    const ERROR_BODY_MAX_BYTES: usize = 1 << 20;
    /// Characters of a non-JSON error body quoted in the message.
    const ERROR_TEXT_CHARS: usize = 500;
    /// Message of an error whose body states none.
    const ERROR_MESSAGE_DEFAULT: &str = "The model's answer failed.";
    /// Error type of an error whose body states none.
    const ERROR_TYPE_DEFAULT: &str = "api_error";

    /// The keep-alive configured by the environment, or `None` when it is off.
    ///
    /// # Arguments
    ///
    /// * `list_paths` - the generation routes and the API each serves
    /// * `body_limit` - the largest request body read, in bytes
    pub(crate) fn from_env(
        list_paths: Vec<(String, KeepAliveApi)>,
        body_limit: usize,
    ) -> Option<Self> {
        let secs = std::env::var(Self::ENV_SECS)
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .filter(|secs| *secs > 0)?;
        let deploy_id = std::env::var(ProviderHeaders::ENV_DEPLOY_ID)
            .ok()
            .filter(|value| !value.is_empty())
            .and_then(|value| HeaderValue::try_from(value).ok());
        Some(Self {
            interval: Duration::from_secs(secs),
            deploy_id,
            list_paths,
            body_limit,
        })
    }

    /// Axum middleware that keeps the silent generation answers of the routes it
    /// wraps alive.
    pub(crate) async fn middleware(
        State(keep): State<Arc<Self>>,
        request: Request,
        next: Next,
    ) -> Response {
        let api = keep
            .list_paths
            .iter()
            .find(|(path, _)| path == request.uri().path())
            .map(|(_, api)| *api);
        let Some(api) = api.filter(|_| request.method() == Method::POST) else {
            return next.run(request).await;
        };
        let (parts, body) = request.into_parts();
        let bytes = match axum::body::to_bytes(body, keep.body_limit).await {
            Ok(bytes) => bytes,
            Err(error) => {
                tracing::warn!(%error, "request body unreadable or too large");
                return ErrorEnvelope::response(
                    api.protocol(),
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "Request payload too large",
                    None,
                );
            }
        };
        let form = AnswerForm {
            api,
            is_stream: AnswerForm::wants_stream(&bytes),
        };
        let request = Request::from_parts(parts, Body::from(bytes));
        keep.answer(form, next.run(request)).await
    }

    /// The answer of `pending` when it comes within the interval, else early
    /// headers and a body that keeps the connection alive until it comes.
    async fn answer<F>(&self, form: AnswerForm, pending: F) -> Response
    where
        F: Future<Output = Response> + Send + 'static,
    {
        let mut pending = Box::pin(pending);
        if let Ok(response) = tokio::time::timeout(self.interval, &mut pending).await {
            return response;
        }
        tracing::info!(
            secs = self.interval.as_secs(),
            is_stream = form.is_stream,
            "keep-alive: headers sent before the answer"
        );
        let interval = self.interval;
        let stream = async_stream::stream! {
            yield Ok::<Bytes, axum::Error>(Bytes::from_static(form.keep_alive()));
            let mut ticker =
                tokio::time::interval_at(tokio::time::Instant::now() + interval, interval);
            let response = loop {
                tokio::select! {
                    response = &mut pending => break response,
                    _ = ticker.tick() => yield Ok(Bytes::from_static(form.keep_alive())),
                }
            };
            if form.accepts(&response) {
                let mut body = response.into_body().into_data_stream();
                while let Some(chunk) = body.next().await {
                    yield chunk;
                }
            } else {
                let status = response.status();
                tracing::warn!(%status, "keep-alive: answer failed after the headers went");
                let bytes = axum::body::to_bytes(response.into_body(), Self::ERROR_BODY_MAX_BYTES)
                    .await
                    .unwrap_or_default();
                yield Ok(Bytes::from(form.failed(status, &bytes)));
            }
        };
        let mut response = (StatusCode::OK, Body::from_stream(stream)).into_response();
        let headers = response.headers_mut();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static(form.content_type()),
        );
        if form.is_stream {
            headers.insert(
                header::CACHE_CONTROL,
                HeaderValue::from_static(Self::CACHE_CONTROL_SSE),
            );
        }
        if let Some(deploy_id) = &self.deploy_id {
            headers.insert(ProviderHeaders::HEADER_DEPLOY_ID, deploy_id.clone());
        }
        response
    }
}

impl KeepAliveApi {
    fn protocol(self) -> Protocol {
        match self {
            Self::Messages => Protocol::Anthropic,
            Self::Chat | Self::Responses => Protocol::OpenAi,
        }
    }
}

/// What a request asked for: its API and whether it streams.
#[derive(Debug, Clone, Copy)]
struct AnswerForm {
    api: KeepAliveApi,
    is_stream: bool,
}

/// The `stream` member of a request body.
#[derive(Deserialize)]
struct StreamFlag {
    #[serde(default)]
    stream: Option<Value>,
}

impl AnswerForm {
    /// Whether a body asks for a stream: its `stream` is the boolean true.
    fn wants_stream(bytes: &[u8]) -> bool {
        serde_json::from_slice::<StreamFlag>(bytes)
            .is_ok_and(|flag| flag.stream == Some(Value::Bool(true)))
    }

    fn content_type(self) -> &'static str {
        if self.is_stream {
            KeepAlive::CONTENT_TYPE_SSE
        } else {
            KeepAlive::CONTENT_TYPE_JSON
        }
    }

    fn keep_alive(self) -> &'static [u8] {
        match (self.is_stream, self.api) {
            (false, _) => KeepAlive::KEEP_JSON,
            (true, KeepAliveApi::Messages) => KeepAlive::KEEP_PING,
            (true, _) => KeepAlive::KEEP_SSE,
        }
    }

    /// Whether an answer fits the early headers: a 200 of the announced kind.
    fn accepts(self, response: &Response) -> bool {
        let content_type = response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        let is_same_kind = if self.is_stream {
            content_type.contains(KeepAlive::CONTENT_TYPE_SSE)
        } else {
            content_type.contains("json")
        };
        response.status() == StatusCode::OK && is_same_kind
    }

    /// The end of a body whose headers went early: the error in the protocol's form.
    fn failed(self, status: StatusCode, bytes: &[u8]) -> Vec<u8> {
        let parsed = serde_json::from_slice::<Value>(bytes).ok();
        let stated =
            parsed
                .as_ref()
                .and_then(Value::as_object)
                .and_then(|body| match body.get("error") {
                    Some(Value::Object(error)) => Some(error.clone()),
                    _ if body.contains_key("message") => Some(body.clone()),
                    _ => None,
                });
        let error = stated.unwrap_or_else(|| {
            let text: String = String::from_utf8_lossy(bytes)
                .trim()
                .chars()
                .take(KeepAlive::ERROR_TEXT_CHARS)
                .collect();
            let message = if text.is_empty() {
                KeepAlive::ERROR_MESSAGE_DEFAULT.to_owned()
            } else {
                text
            };
            let mut error = Map::new();
            error.insert("message".to_owned(), json!(message));
            error.insert("type".to_owned(), json!(KeepAlive::ERROR_TYPE_DEFAULT));
            error
        });
        let message = match error.get("message") {
            Some(Value::String(message)) => message.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        let error_type = error
            .get("type")
            .filter(|value| value.as_str().is_some_and(|text| !text.is_empty()))
            .cloned()
            .unwrap_or_else(|| json!(KeepAlive::ERROR_TYPE_DEFAULT));
        let envelope = match self.api {
            KeepAliveApi::Messages => json!({
                "type": "error",
                "error": {"type": error_type, "message": message},
            }),
            KeepAliveApi::Chat | KeepAliveApi::Responses => json!({
                "error": {
                    "message": message,
                    "type": error_type,
                    "param": error.get("param").cloned().unwrap_or(Value::Null),
                    "code": error.get("code").cloned().unwrap_or_else(|| json!(status.as_u16())),
                }
            }),
        };
        let data = envelope.to_string();
        if !self.is_stream {
            return data.into_bytes();
        }
        match self.api {
            KeepAliveApi::Messages => format!("event: error\ndata: {data}\n\n").into_bytes(),
            KeepAliveApi::Responses => {
                let mut event = envelope["error"].clone();
                event["type"] = json!("error");
                event["sequence_number"] = json!(0);
                format!("event: error\ndata: {event}\n\n").into_bytes()
            }
            KeepAliveApi::Chat => format!("data: {data}\n\ndata: [DONE]\n\n").into_bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    const PATH_CHAT: &str = "/v1/chat/completions";
    const PATH_RESPONSES: &str = "/v1/responses";
    const PATH_MESSAGES: &str = "/v1/messages";
    const DEPLOY_ID: &str = "kimik31pro_nvl72_v0";
    const INTERVAL: Duration = Duration::from_secs(30);

    fn keep() -> KeepAlive {
        KeepAlive {
            interval: INTERVAL,
            deploy_id: Some(HeaderValue::from_static(DEPLOY_ID)),
            list_paths: vec![
                (PATH_CHAT.to_owned(), KeepAliveApi::Chat),
                (PATH_RESPONSES.to_owned(), KeepAliveApi::Responses),
                (PATH_MESSAGES.to_owned(), KeepAliveApi::Messages),
            ],
            body_limit: 1 << 20,
        }
    }

    /// A router whose generation routes answer `answer` after `delay`.
    fn router(delay: Duration, answer: fn() -> Response) -> axum::Router {
        let handler = move || async move {
            tokio::time::sleep(delay).await;
            answer()
        };
        axum::Router::new()
            .route(PATH_CHAT, post(handler))
            .route(PATH_RESPONSES, post(handler))
            .route(PATH_MESSAGES, post(handler))
            .layer(axum::middleware::from_fn_with_state(
                Arc::new(keep()),
                KeepAlive::middleware,
            ))
    }

    fn whole_answer() -> Response {
        axum::Json(json!({"object": "chat.completion"})).into_response()
    }

    fn stream_answer() -> Response {
        (
            [(header::CONTENT_TYPE, KeepAlive::CONTENT_TYPE_SSE)],
            "data: {}\n\ndata: [DONE]\n\n",
        )
            .into_response()
    }

    fn overloaded_answer() -> Response {
        (
            StatusCode::TOO_MANY_REQUESTS,
            axum::Json(
                json!({"error": {"message": "busy", "type": "Error", "param": null, "code": 429}}),
            ),
        )
            .into_response()
    }

    async fn call(router: axum::Router, path: &str, is_stream: bool) -> (Response, String) {
        let request = Request::post(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({"stream": is_stream}).to_string()))
            .unwrap();
        let response = router.oneshot(request).await.unwrap();
        let (parts, body) = response.into_parts();
        let bytes = body.collect().await.unwrap().to_bytes();
        (
            Response::from_parts(parts, Body::empty()),
            String::from_utf8(bytes.to_vec()).unwrap(),
        )
    }

    #[tokio::test(start_paused = true)]
    async fn quick_answers_pass_unchanged() {
        let (response, body) = call(
            router(Duration::from_secs(1), overloaded_answer),
            PATH_CHAT,
            false,
        )
        .await;
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(body.contains("busy"));
        assert!(!body.starts_with('\n'));
    }

    #[tokio::test(start_paused = true)]
    async fn silent_whole_answer_gets_early_headers_and_blank_lines() {
        let (response, body) = call(
            router(Duration::from_secs(70), whole_answer),
            PATH_CHAT,
            false,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
        assert_eq!(
            response.headers()[ProviderHeaders::HEADER_DEPLOY_ID],
            DEPLOY_ID
        );
        assert_eq!(body, "\n\n{\"object\":\"chat.completion\"}");
    }

    #[tokio::test(start_paused = true)]
    async fn silent_streams_get_comments_or_pings() {
        let (response, body) = call(
            router(Duration::from_secs(40), stream_answer),
            PATH_CHAT,
            true,
        )
        .await;
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/event-stream"
        );
        assert_eq!(response.headers()[header::CACHE_CONTROL], "no-cache");
        assert_eq!(body, ": keep-alive\n\ndata: {}\n\ndata: [DONE]\n\n");

        let (_, body) = call(
            router(Duration::from_secs(40), stream_answer),
            PATH_MESSAGES,
            true,
        )
        .await;
        assert!(body.starts_with("event: ping\ndata: {\"type\": \"ping\"}\n\ndata: {}"));
    }

    #[tokio::test(start_paused = true)]
    async fn late_errors_end_the_body_in_protocol_form() {
        let late = |path, is_stream| async move {
            call(
                router(Duration::from_secs(40), overloaded_answer),
                path,
                is_stream,
            )
            .await
        };

        let (response, body) = late(PATH_CHAT, false).await;
        assert_eq!(response.status(), StatusCode::OK);
        let error: Value = serde_json::from_str(body.trim_start()).unwrap();
        assert_eq!(error["error"]["message"], "busy");
        assert_eq!(error["error"]["code"], 429);

        let (_, body) = late(PATH_CHAT, true).await;
        let rest = body.strip_prefix(": keep-alive\n\ndata: ").unwrap();
        assert!(rest.ends_with("\n\ndata: [DONE]\n\n"));

        let (_, body) = late(PATH_MESSAGES, true).await;
        let data = body.split("event: error\ndata: ").nth(1).unwrap().trim();
        let event: Value = serde_json::from_str(data).unwrap();
        assert_eq!(event["type"], "error");
        assert_eq!(event["error"]["message"], "busy");

        let (_, body) = late(PATH_RESPONSES, true).await;
        let data = body.split("event: error\ndata: ").nth(1).unwrap().trim();
        let event: Value = serde_json::from_str(data).unwrap();
        assert_eq!(event["type"], "error");
        assert_eq!(event["sequence_number"], 0);
        assert_eq!(event["message"], "busy");
    }

    #[tokio::test(start_paused = true)]
    async fn other_routes_pass_unchanged() {
        let router = axum::Router::new()
            .route("/v1/models", post(|| async { "ok" }))
            .layer(axum::middleware::from_fn_with_state(
                Arc::new(keep()),
                KeepAlive::middleware,
            ));
        let (response, body) = call(router, "/v1/models", false).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(body, "ok");
    }

    #[test]
    fn only_boolean_true_asks_for_a_stream() {
        assert!(AnswerForm::wants_stream(br#"{"stream": true}"#));
        assert!(!AnswerForm::wants_stream(br#"{"stream": "true"}"#));
        assert!(!AnswerForm::wants_stream(br#"{"model": "m"}"#));
        assert!(!AnswerForm::wants_stream(b"not json"));
    }
}
