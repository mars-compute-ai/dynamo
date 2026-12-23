// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::Response;
use sha2::{Digest, Sha256};

use super::error_envelope::{ApiSurface, ErrorEnvelope};

/// Admits only requests that carry the API gateway's key.
///
/// The key is read from [`Self::ENV_KEY`]; with it unset nothing is checked. A
/// request presents it as `Authorization: Bearer <key>`, or as `x-api-key`, which
/// Anthropic clients send. Probes of the health, liveness and metrics paths are
/// not checked. A request without the key is answered 401 in its protocol's
/// error shape. The key never reaches a log.
#[derive(Clone)]
pub(crate) struct GatewayAuth {
    key_digest: [u8; Self::DIGEST_BYTES],
    surface: ApiSurface,
    list_open_paths: Vec<String>,
}

impl GatewayAuth {
    /// Environment name of the gateway's key.
    pub(crate) const ENV_KEY: &str = "DYN_GATEWAY_API_KEY";
    /// Scheme of the `Authorization` header that carries the key.
    const BEARER_PREFIX: &str = "Bearer ";
    /// Header Anthropic clients send their key in.
    const HEADER_API_KEY: &str = "x-api-key";
    /// Length of the digest the key is compared through.
    const DIGEST_BYTES: usize = 32;
    /// Message of the 401 answer.
    const MESSAGE_REFUSED: &str = "Incorrect API key provided.";
    /// OpenAI `error.code` of the 401 answer.
    const CODE_INVALID_API_KEY: &str = "invalid_api_key";

    /// The check configured by [`Self::ENV_KEY`], or `None` when it is unset or empty.
    ///
    /// # Arguments
    ///
    /// * `list_open_paths` - paths whose `GET` requests are never checked
    pub(crate) fn from_env(surface: ApiSurface, list_open_paths: Vec<String>) -> Option<Self> {
        let key = std::env::var(Self::ENV_KEY)
            .ok()
            .filter(|key| !key.is_empty())?;
        Some(Self::new(&key, surface, list_open_paths))
    }

    fn new(key: &str, surface: ApiSurface, list_open_paths: Vec<String>) -> Self {
        Self {
            key_digest: Self::digest(key.as_bytes()),
            surface,
            list_open_paths,
        }
    }

    /// Axum middleware that refuses requests of the routes it wraps without the key.
    pub(crate) async fn middleware(
        State(auth): State<Arc<Self>>,
        request: Request,
        next: Next,
    ) -> Response {
        if auth.is_open(request.method(), request.uri().path())
            || auth.is_presented(request.headers())
        {
            return next.run(request).await;
        }
        tracing::warn!(
            method = %request.method(),
            path = request.uri().path(),
            "request refused: gateway key missing or wrong"
        );
        ErrorEnvelope::response(
            auth.surface.protocol_of(request.uri().path()),
            StatusCode::UNAUTHORIZED,
            Self::MESSAGE_REFUSED,
            Some(Self::CODE_INVALID_API_KEY),
        )
    }

    fn is_open(&self, method: &Method, path: &str) -> bool {
        method == Method::GET && self.list_open_paths.iter().any(|open| open == path)
    }

    /// Whether a request's headers present the key.
    fn is_presented(&self, headers: &HeaderMap) -> bool {
        let bearer = headers
            .get(header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix(Self::BEARER_PREFIX));
        let api_key = headers
            .get(Self::HEADER_API_KEY)
            .and_then(|value| value.to_str().ok());
        [bearer, api_key]
            .into_iter()
            .flatten()
            .any(|presented| self.matches(presented.trim()))
    }

    /// Compare a presented key with the configured one in time independent of
    /// where they differ.
    fn matches(&self, presented: &str) -> bool {
        let digest = Self::digest(presented.as_bytes());
        digest
            .iter()
            .zip(self.key_digest.iter())
            .fold(0u8, |difference, (left, right)| difference | (left ^ right))
            == 0
    }

    fn digest(bytes: &[u8]) -> [u8; Self::DIGEST_BYTES] {
        Sha256::digest(bytes).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::routing::{get, post};
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use tower::ServiceExt;

    const KEY: &str = "dummy-gateway-key";

    fn router() -> axum::Router {
        let auth = GatewayAuth::new(
            KEY,
            ApiSurface::new(Some(Arc::from("/v1/messages"))),
            vec!["/health".to_string()],
        );
        axum::Router::new()
            .route("/v1/chat/completions", post(|| async { "ok" }))
            .route("/v1/messages", post(|| async { "ok" }))
            .route("/health", get(|| async { "ok" }))
            .layer(axum::middleware::from_fn_with_state(
                Arc::new(auth),
                GatewayAuth::middleware,
            ))
    }

    async fn call(request: Request) -> (StatusCode, Value) {
        let response = router().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, body)
    }

    fn post_with(path: &str, header: Option<(&str, &str)>) -> Request {
        let mut builder = Request::builder().method("POST").uri(path);
        if let Some((name, value)) = header {
            builder = builder.header(name, value);
        }
        builder.body(Body::empty()).unwrap()
    }

    #[tokio::test]
    async fn the_gateway_key_is_admitted() {
        let bearer = format!("Bearer {KEY}");
        for header in [("authorization", bearer.as_str()), ("x-api-key", KEY)] {
            let (status, _) = call(post_with("/v1/chat/completions", Some(header))).await;
            assert_eq!(status, StatusCode::OK, "{}", header.0);
        }
    }

    #[tokio::test]
    async fn a_missing_or_wrong_key_is_refused_in_the_protocol_shape() {
        let (status, body) = call(post_with("/v1/chat/completions", None)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(
            body,
            json!({"error": {
                "object": "error",
                "message": "Incorrect API key provided.",
                "type": "Unauthorized",
                "param": null,
                "code": "invalid_api_key"
            }})
        );
        let (status, body) = call(post_with(
            "/v1/messages",
            Some(("authorization", "Bearer dummy-gateway-kez")),
        ))
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "authentication_error");
        assert!(!body.to_string().contains("dummy"));
    }

    #[tokio::test]
    async fn health_probes_are_not_checked() {
        let request = Request::builder()
            .uri("/health")
            .body(Body::empty())
            .unwrap();
        let (status, _) = call(request).await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = call(post_with("/health", None)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }
}
