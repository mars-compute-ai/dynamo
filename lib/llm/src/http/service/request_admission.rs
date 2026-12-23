// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::Response;
use thiserror::Error;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use super::error_envelope::{ApiSurface, ErrorEnvelope};
use super::service_v2::InflightResponseBody;

/// A setting of [`RequestAdmission`] that does not parse.
#[derive(Debug, Error)]
pub(crate) enum AdmissionConfigError {
    /// The variable holds something other than a non-negative integer.
    #[error("{env} must be a non-negative integer, got {value:?}")]
    NotACount {
        env: &'static str,
        value: String,
        #[source]
        source: std::num::ParseIntError,
    },
}

/// Bounds the generation requests the frontend serves at once, answering 429
/// with `Retry-After` beyond the bound, as the replaced PD router did.
///
/// A request holds one of [`Self::ENV_MAX_INFLIGHT`] slots from admission until
/// its answer, stream included, ends or is dropped. A request that finds no
/// free slot waits for one in a queue of at most [`Self::ENV_MAX_QUEUED`], for at
/// most [`Self::ENV_QUEUE_TIMEOUT_SECS`]; with the queue full or the wait over it
/// is refused. Only `POST` requests are limited, token counting excepted. Every
/// 429, 503 or overload answer of the limited routes, the router's own load
/// shedding included, says when to retry. Off unless a limit or
/// [`Self::ENV_RETRY_AFTER_SECS`] is set.
pub(crate) struct RequestAdmission {
    slots: Option<Arc<Semaphore>>,
    max_queued: usize,
    num_queued: AtomicUsize,
    queue_timeout: Duration,
    retry_after: HeaderValue,
    surface: ApiSurface,
}

impl RequestAdmission {
    /// Environment name of the most generation requests served at once.
    pub(crate) const ENV_MAX_INFLIGHT: &str = "DYN_HTTP_ADMIT_MAX_INFLIGHT";
    /// Environment name of the most requests waiting for a slot.
    pub(crate) const ENV_MAX_QUEUED: &str = "DYN_HTTP_ADMIT_MAX_QUEUED";
    /// Environment name of the longest wait for a slot, in seconds.
    pub(crate) const ENV_QUEUE_TIMEOUT_SECS: &str = "DYN_HTTP_ADMIT_QUEUE_TIMEOUT_SECS";
    /// Environment name of the `Retry-After` seconds of a refusal.
    pub(crate) const ENV_RETRY_AFTER_SECS: &str = "DYN_HTTP_RETRY_AFTER_SECS";
    /// Default longest wait for a slot.
    const QUEUE_TIMEOUT_SECS_DEFAULT: u64 = 60;
    /// Default `Retry-After`, the PD router's value.
    const RETRY_AFTER_SECS_DEFAULT: u64 = 30;
    /// Path endings of token-counting routes, which are never limited.
    const LIST_UNLIMITED_SUFFIXES: [&str; 2] = ["/count_tokens", "/input_tokens"];
    /// Status Dynamo's overload answer uses by default.
    const STATUS_SITE_OVERLOADED: u16 = 529;
    /// Message of a refusal.
    const MESSAGE_BUSY: &str = "The service is serving too many requests; retry later.";
    /// OpenAI `error.code` of a refusal.
    const CODE_RATE_LIMIT_EXCEEDED: &str = "rate_limit_exceeded";

    /// The admission configured by the environment, or `None` when it is off.
    ///
    /// # Errors
    ///
    /// [`AdmissionConfigError::NotACount`] when a variable does not parse.
    pub(crate) fn from_env(surface: ApiSurface) -> Result<Option<Self>, AdmissionConfigError> {
        let max_inflight = Self::count_from_env(Self::ENV_MAX_INFLIGHT)?.filter(|count| *count > 0);
        let retry_after_secs = Self::count_from_env(Self::ENV_RETRY_AFTER_SECS)?;
        if max_inflight.is_none() && retry_after_secs.is_none() {
            return Ok(None);
        }
        let max_queued = Self::count_from_env(Self::ENV_MAX_QUEUED)?.unwrap_or_default();
        let queue_timeout_secs = Self::count_from_env(Self::ENV_QUEUE_TIMEOUT_SECS)?
            .map_or(Self::QUEUE_TIMEOUT_SECS_DEFAULT, Self::seconds);
        Ok(Some(Self::new(AdmissionLimits {
            max_inflight,
            max_queued,
            queue_timeout: Duration::from_secs(queue_timeout_secs),
            retry_after_secs: retry_after_secs
                .map_or(Self::RETRY_AFTER_SECS_DEFAULT, Self::seconds),
            surface,
        })))
    }

    fn new(limits: AdmissionLimits) -> Self {
        Self {
            slots: limits
                .max_inflight
                .map(|count| Arc::new(Semaphore::new(count))),
            max_queued: limits.max_queued,
            num_queued: AtomicUsize::new(0),
            queue_timeout: limits.queue_timeout,
            retry_after: HeaderValue::from(limits.retry_after_secs),
            surface: limits.surface,
        }
    }

    fn seconds(count: usize) -> u64 {
        u64::try_from(count).unwrap_or(u64::MAX)
    }

    fn count_from_env(env: &'static str) -> Result<Option<usize>, AdmissionConfigError> {
        let Ok(value) = std::env::var(env) else {
            return Ok(None);
        };
        let value = value.trim().to_owned();
        if value.is_empty() {
            return Ok(None);
        }
        value
            .parse::<usize>()
            .map(Some)
            .map_err(|source| AdmissionConfigError::NotACount { env, value, source })
    }

    /// Axum middleware that admits the requests of the routes it wraps.
    pub(crate) async fn middleware(
        State(admission): State<Arc<Self>>,
        request: Request,
        next: Next,
    ) -> Response {
        let path = request.uri().path().to_owned();
        let slots = admission
            .slots
            .as_ref()
            .filter(|_| Self::is_limited(request.method(), &path));
        let Some(slots) = slots else {
            return admission.with_retry_after(next.run(request).await);
        };
        let Some(permit) = admission.acquire(slots).await else {
            tracing::warn!(
                path,
                queued = admission.num_queued.load(Ordering::Relaxed),
                "request refused: admission limit reached"
            );
            let response = ErrorEnvelope::response(
                admission.surface.protocol_of(&path),
                StatusCode::TOO_MANY_REQUESTS,
                Self::MESSAGE_BUSY,
                Some(Self::CODE_RATE_LIMIT_EXCEEDED),
            );
            return admission.with_retry_after(response);
        };
        let response = admission.with_retry_after(next.run(request).await);
        let (parts, body) = response.into_parts();
        Response::from_parts(parts, Body::new(InflightResponseBody::new(body, permit)))
    }

    fn is_limited(method: &Method, path: &str) -> bool {
        method == Method::POST
            && !Self::LIST_UNLIMITED_SUFFIXES
                .iter()
                .any(|suffix| path.ends_with(suffix))
    }

    /// A slot, at once or after a wait in the queue; `None` when refused.
    async fn acquire(&self, slots: &Arc<Semaphore>) -> Option<OwnedSemaphorePermit> {
        if let Ok(permit) = Arc::clone(slots).try_acquire_owned() {
            return Some(permit);
        }
        let _place = QueuePlace::take(&self.num_queued, self.max_queued)?;
        tokio::time::timeout(self.queue_timeout, Arc::clone(slots).acquire_owned())
            .await
            .ok()?
            .ok()
    }

    fn with_retry_after(&self, mut response: Response) -> Response {
        let status = response.status();
        let is_load_refusal = status == StatusCode::TOO_MANY_REQUESTS
            || status == StatusCode::SERVICE_UNAVAILABLE
            || status.as_u16() == Self::STATUS_SITE_OVERLOADED;
        if is_load_refusal && !response.headers().contains_key(header::RETRY_AFTER) {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, self.retry_after.clone());
        }
        response
    }
}

/// The settings a [`RequestAdmission`] is built from.
struct AdmissionLimits {
    max_inflight: Option<usize>,
    max_queued: usize,
    queue_timeout: Duration,
    retry_after_secs: u64,
    surface: ApiSurface,
}

/// A request's place in the admission queue, given back when it leaves.
struct QueuePlace<'a> {
    num_queued: &'a AtomicUsize,
}

impl<'a> QueuePlace<'a> {
    /// Take a place when fewer than `max_queued` are taken.
    fn take(num_queued: &'a AtomicUsize, max_queued: usize) -> Option<Self> {
        num_queued
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < max_queued).then_some(count + 1)
            })
            .ok()?;
        Some(Self { num_queued })
    }
}

impl Drop for QueuePlace<'_> {
    fn drop(&mut self) {
        self.num_queued.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;
    use http_body_util::BodyExt;
    use serde_json::Value;
    use tokio::sync::Notify;
    use tower::ServiceExt;

    fn admission(max_queued: usize, queue_timeout: Duration) -> Arc<RequestAdmission> {
        Arc::new(RequestAdmission::new(AdmissionLimits {
            max_inflight: Some(1),
            max_queued,
            queue_timeout,
            retry_after_secs: 30,
            surface: ApiSurface::new(Some(Arc::from("/v1/messages"))),
        }))
    }

    fn router(admission: Arc<RequestAdmission>, release: Arc<Notify>) -> axum::Router {
        let hold = move || {
            let release = Arc::clone(&release);
            async move {
                release.notified().await;
                "done"
            }
        };
        axum::Router::new()
            .route("/v1/chat/completions", post(hold.clone()))
            .route("/v1/messages", post(hold))
            .route("/v1/messages/count_tokens", post(|| async { "3" }))
            .route(
                "/v1/responses",
                post(|| async { (StatusCode::from_u16(529).unwrap(), "overloaded") }),
            )
            .layer(axum::middleware::from_fn_with_state(
                admission,
                RequestAdmission::middleware,
            ))
    }

    fn post_to(path: &str) -> Request {
        Request::builder()
            .method("POST")
            .uri(path)
            .body(Body::empty())
            .unwrap()
    }

    async fn json_of(response: Response) -> Value {
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn requests_past_slots_and_queue_get_429_with_retry_after() {
        let admission = admission(1, Duration::from_secs(30));
        let release = Arc::new(Notify::new());
        let app = router(Arc::clone(&admission), Arc::clone(&release));

        let first = tokio::spawn(app.clone().oneshot(post_to("/v1/chat/completions")));
        tokio::task::yield_now().await;
        while admission.slots.as_ref().unwrap().available_permits() > 0 {
            tokio::task::yield_now().await;
        }
        let second = tokio::spawn(app.clone().oneshot(post_to("/v1/chat/completions")));
        while admission.num_queued.load(Ordering::Acquire) == 0 {
            tokio::task::yield_now().await;
        }

        let refused = app
            .clone()
            .oneshot(post_to("/v1/chat/completions"))
            .await
            .unwrap();
        assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(refused.headers()[header::RETRY_AFTER], "30");
        let body = json_of(refused).await;
        assert_eq!(body["error"]["type"], "Too Many Requests");
        assert_eq!(body["error"]["code"], "rate_limit_exceeded");

        let refused = app.clone().oneshot(post_to("/v1/messages")).await.unwrap();
        let body = json_of(refused).await;
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "rate_limit_error");

        let counted = app
            .clone()
            .oneshot(post_to("/v1/messages/count_tokens"))
            .await
            .unwrap();
        assert_eq!(counted.status(), StatusCode::OK);

        release.notify_one();
        let first = first.await.unwrap().unwrap();
        assert_eq!(first.status(), StatusCode::OK);
        first.into_body().collect().await.unwrap();
        while admission.num_queued.load(Ordering::Acquire) > 0 {
            tokio::task::yield_now().await;
        }
        release.notify_one();
        let second = second.await.unwrap().unwrap();
        assert_eq!(second.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn a_wait_past_the_timeout_is_refused() {
        let admission = admission(1, Duration::from_millis(50));
        let release = Arc::new(Notify::new());
        let app = router(Arc::clone(&admission), Arc::clone(&release));
        let first = tokio::spawn(app.clone().oneshot(post_to("/v1/chat/completions")));
        while admission.slots.as_ref().unwrap().available_permits() > 0 {
            tokio::task::yield_now().await;
        }
        let refused = app.oneshot(post_to("/v1/chat/completions")).await.unwrap();
        assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(admission.num_queued.load(Ordering::Acquire), 0);
        release.notify_one();
        first.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn the_slot_is_held_until_the_answer_body_ends() {
        let admission = admission(0, Duration::from_secs(1));
        let app = axum::Router::new()
            .route("/v1/chat/completions", post(|| async { "streamed" }))
            .layer(axum::middleware::from_fn_with_state(
                Arc::clone(&admission),
                RequestAdmission::middleware,
            ));
        let response = app.oneshot(post_to("/v1/chat/completions")).await.unwrap();
        assert_eq!(admission.slots.as_ref().unwrap().available_permits(), 0);
        response.into_body().collect().await.unwrap();
        assert_eq!(admission.slots.as_ref().unwrap().available_permits(), 1);
    }

    #[tokio::test]
    async fn overload_answers_get_retry_after() {
        let app = router(
            admission(0, Duration::from_secs(1)),
            Arc::new(Notify::new()),
        );
        let response = app.oneshot(post_to("/v1/responses")).await.unwrap();
        assert_eq!(response.status().as_u16(), 529);
        assert_eq!(response.headers()[header::RETRY_AFTER], "30");
    }
}
