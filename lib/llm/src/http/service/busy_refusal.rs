// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use dynamo_runtime::config::env_is_truthy;
use serde_json::json;

use super::error::{Protocol, overload_status_code};
use super::error_envelope::ApiSurface;
use super::request_admission::RequestAdmission;

/// Answers the router's load shedding and a missing worker the way the
/// replaced PD router did (requirement R19).
///
/// Dynamo answers a request no worker can take because every eligible one is
/// past its busy threshold with its overload status (`DYN_HTTP_OVERLOAD_STATUS_CODE`,
/// 529 by default) and `Service temporarily overloaded`; the PD router answered
/// 429 with `Retry-After` and the message [`Self::MESSAGE_BUSY`], which the
/// gateway retries. A 503, no worker able to serve, gets the PD router's
/// [`Self::MESSAGE_UNAVAILABLE`]. Both are written in the protocol's error shape
/// with the status as the OpenAI `code`. Only `POST` answers of the routes it
/// wraps change; off unless [`Self::ENV_ENABLE`] is truthy.
#[derive(Debug, Clone)]
pub(crate) struct BusyRefusal {
    surface: ApiSurface,
    retry_after: HeaderValue,
}

impl BusyRefusal {
    /// Environment switch; any truthy value turns the rewrite on.
    pub(crate) const ENV_ENABLE: &str = "DYN_HTTP_BUSY_AS_429";
    /// Message of a load-shedding refusal, the PD router's.
    pub(crate) const MESSAGE_BUSY: &str =
        "the instance serving this conversation is overloaded; retry later";
    /// Message of an answer no worker could serve, the PD router's.
    pub(crate) const MESSAGE_UNAVAILABLE: &str =
        "no healthy prefill and decode instance could serve the request";
    /// OpenAI `error.object` of every error.
    const OPENAI_OBJECT_ERROR: &str = "error";
    /// OpenAI `error.type` the PD router wrote for statuses other than 400.
    const OPENAI_TYPE_ERROR: &str = "Error";
    /// Default `Retry-After` seconds, the PD router's value.
    const RETRY_AFTER_SECS_DEFAULT: u64 = 30;

    /// The rewrite configured by the environment, or `None` when it is off.
    ///
    /// `Retry-After` takes [`RequestAdmission::ENV_RETRY_AFTER_SECS`] when it
    /// holds a count, else 30 seconds.
    pub(crate) fn from_env(surface: ApiSurface) -> Option<Self> {
        if !env_is_truthy(Self::ENV_ENABLE) {
            return None;
        }
        let retry_after_secs = std::env::var(RequestAdmission::ENV_RETRY_AFTER_SECS)
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(Self::RETRY_AFTER_SECS_DEFAULT);
        Some(Self::new(surface, retry_after_secs))
    }

    fn new(surface: ApiSurface, retry_after_secs: u64) -> Self {
        Self {
            surface,
            retry_after: HeaderValue::from(retry_after_secs),
        }
    }

    /// Axum middleware that rewrites the overload and unavailable answers of the
    /// routes it wraps.
    pub(crate) async fn middleware(
        State(refusal): State<Arc<Self>>,
        request: Request,
        next: Next,
    ) -> Response {
        let is_post = request.method() == Method::POST;
        let protocol = refusal.surface.protocol_of(request.uri().path());
        let response = next.run(request).await;
        if !is_post {
            return response;
        }
        let status = response.status();
        if status == overload_status_code() || status == StatusCode::TOO_MANY_REQUESTS {
            let mut refused =
                Self::error_response(protocol, StatusCode::TOO_MANY_REQUESTS, Self::MESSAGE_BUSY);
            let retry_after = response
                .headers()
                .get(header::RETRY_AFTER)
                .cloned()
                .unwrap_or_else(|| refusal.retry_after.clone());
            refused
                .headers_mut()
                .insert(header::RETRY_AFTER, retry_after);
            return refused;
        }
        if status == StatusCode::SERVICE_UNAVAILABLE {
            return Self::error_response(protocol, status, Self::MESSAGE_UNAVAILABLE);
        }
        response
    }

    /// An error answer in the PD router's OpenAI shape, or the Anthropic shape.
    fn error_response(protocol: Protocol, status: StatusCode, message: &str) -> Response {
        let body = match protocol {
            Protocol::OpenAi => json!({
                "error": {
                    "object": Self::OPENAI_OBJECT_ERROR,
                    "message": message,
                    "type": Self::OPENAI_TYPE_ERROR,
                    "param": null,
                    "code": status.as_u16(),
                }
            }),
            Protocol::Anthropic => json!({
                "type": "error",
                "error": {
                    "type": super::anthropic::anthropic_error_type_for_status(status, "api_error"),
                    "message": message,
                }
            }),
        };
        (status, axum::Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::routing::post;
    use http_body_util::BodyExt;
    use serde_json::Value;
    use tower::ServiceExt;

    const PATH_CHAT: &str = "/v1/chat/completions";
    const PATH_MESSAGES: &str = "/v1/messages";

    fn router(status: StatusCode) -> axum::Router {
        let refusal = BusyRefusal::new(ApiSurface::new(Some(PATH_MESSAGES.into())), 30);
        axum::Router::new()
            .route(PATH_CHAT, post(move || async move { status }))
            .route(PATH_MESSAGES, post(move || async move { status }))
            .layer(axum::middleware::from_fn_with_state(
                Arc::new(refusal),
                BusyRefusal::middleware,
            ))
    }

    async fn call(router: axum::Router, path: &str) -> (StatusCode, Option<String>, Value) {
        let request = Request::post(path).body(Body::empty()).unwrap();
        let response = router.oneshot(request).await.unwrap();
        let status = response.status();
        let retry_after = response
            .headers()
            .get(header::RETRY_AFTER)
            .map(|value| value.to_str().unwrap().to_owned());
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, retry_after, body)
    }

    #[tokio::test]
    async fn overload_becomes_429_with_the_pd_router_body() {
        let (status, retry_after, body) = call(router(overload_status_code()), PATH_CHAT).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(retry_after.as_deref(), Some("30"));
        assert_eq!(
            body,
            json!({"error": {
                "object": "error",
                "message": BusyRefusal::MESSAGE_BUSY,
                "type": "Error",
                "param": null,
                "code": 429,
            }})
        );
    }

    #[tokio::test]
    async fn overload_on_messages_is_a_rate_limit_error() {
        let (status, retry_after, body) = call(router(overload_status_code()), PATH_MESSAGES).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(retry_after.as_deref(), Some("30"));
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "rate_limit_error");
        assert_eq!(body["error"]["message"], BusyRefusal::MESSAGE_BUSY);
    }

    #[tokio::test]
    async fn unavailable_keeps_503_with_the_pd_router_message() {
        let (status, retry_after, body) =
            call(router(StatusCode::SERVICE_UNAVAILABLE), PATH_CHAT).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(retry_after, None);
        assert_eq!(body["error"]["message"], BusyRefusal::MESSAGE_UNAVAILABLE);
        assert_eq!(body["error"]["code"], 503);
    }

    #[tokio::test]
    async fn other_answers_pass_unchanged() {
        for status in [
            StatusCode::OK,
            StatusCode::BAD_REQUEST,
            StatusCode::BAD_GATEWAY,
        ] {
            let (seen, retry_after, _) = call(router(status), PATH_CHAT).await;
            assert_eq!(seen, status);
            assert_eq!(retry_after, None);
        }
    }
}
