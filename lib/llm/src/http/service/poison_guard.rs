// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{Method, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use tokio::time::Instant;

use super::error_envelope::{ApiSurface, ErrorEnvelope};

/// Refuses for a while a request body that keeps failing the workers, as the
/// replaced PD router did with requests that failed a prefill twice.
///
/// Dynamo's request migration (`--migration-limit`) already bounds what one
/// request can do: it is tried on at most limit + 1 workers. Nothing remembers
/// it across requests, though, so a client or gateway that resends a request
/// that crashes workers spends that many workers on every try. This guard
/// counts, per request body, the answers that ended in a server fault (5xx
/// other than 503 and the overload statuses, which are load, not faults); after
/// [`Self::FAILURES_TO_POISON`] within [`Self::ENV_SECS`] seconds the same body
/// is answered 503 with [`Self::MESSAGE_POISON`] for that long, without reaching
/// a worker. Off unless the variable holds a positive count.
#[derive(Debug)]
pub(crate) struct PoisonGuard {
    window: Duration,
    surface: ApiSurface,
    body_limit: usize,
    map_entries: Mutex<HashMap<u64, Suspect>>,
}

/// The faults of one request body.
#[derive(Debug, Clone, Copy)]
struct Suspect {
    num_failures: u32,
    first_failed_at: Instant,
    poisoned_until: Option<Instant>,
}

impl PoisonGuard {
    /// Environment name of the window and refusal time, in seconds; unset or 0 is off.
    pub(crate) const ENV_SECS: &str = "DYN_HTTP_POISON_SECS";
    /// Faults of one body within the window that get it refused.
    const FAILURES_TO_POISON: u32 = 2;
    /// Bodies remembered before expired ones are dropped.
    const ENTRIES_PRUNE_AT: usize = 4096;
    /// Message of a refusal, the PD router's.
    pub(crate) const MESSAGE_POISON: &str =
        "this request failed a serving instance moments ago and is not retried yet";

    /// The guard configured by the environment, or `None` when it is off.
    ///
    /// # Arguments
    ///
    /// * `body_limit` - the largest request body read, in bytes
    pub(crate) fn from_env(surface: ApiSurface, body_limit: usize) -> Option<Self> {
        let secs = std::env::var(Self::ENV_SECS)
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .filter(|secs| *secs > 0)?;
        Some(Self::new(surface, Duration::from_secs(secs), body_limit))
    }

    fn new(surface: ApiSurface, window: Duration, body_limit: usize) -> Self {
        Self {
            window,
            surface,
            body_limit,
            map_entries: Mutex::new(HashMap::new()),
        }
    }

    /// Axum middleware that guards the `POST` routes it wraps.
    pub(crate) async fn middleware(
        State(guard): State<Arc<Self>>,
        request: Request,
        next: Next,
    ) -> Response {
        if request.method() != Method::POST {
            return next.run(request).await;
        }
        let protocol = guard.surface.protocol_of(request.uri().path());
        let (parts, body) = request.into_parts();
        let bytes = match axum::body::to_bytes(body, guard.body_limit).await {
            Ok(bytes) => bytes,
            Err(error) => {
                tracing::warn!(%error, "request body unreadable or too large");
                return ErrorEnvelope::response(
                    protocol,
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "Request payload too large",
                    None,
                );
            }
        };
        let fingerprint = Self::fingerprint(&bytes);
        if guard.is_poisoned(fingerprint, Instant::now()) {
            tracing::warn!(
                fingerprint,
                "request refused: it failed workers moments ago"
            );
            return ErrorEnvelope::response(
                protocol,
                StatusCode::SERVICE_UNAVAILABLE,
                Self::MESSAGE_POISON,
                None,
            );
        }
        let response = next
            .run(Request::from_parts(parts, Body::from(bytes)))
            .await;
        if Self::is_fault(response.status()) {
            guard.record_fault(fingerprint, Instant::now());
        }
        response
    }

    fn fingerprint(bytes: &[u8]) -> u64 {
        let mut hasher = DefaultHasher::new();
        bytes.hash(&mut hasher);
        hasher.finish()
    }

    /// Whether a status is a worker fault: a 5xx that is not load shedding.
    fn is_fault(status: StatusCode) -> bool {
        status.is_server_error()
            && status != StatusCode::SERVICE_UNAVAILABLE
            && status != super::error::overload_status_code()
    }

    fn is_poisoned(&self, fingerprint: u64, now: Instant) -> bool {
        let map_entries = self.map_entries.lock().expect("poison map lock");
        map_entries
            .get(&fingerprint)
            .and_then(|suspect| suspect.poisoned_until)
            .is_some_and(|until| now < until)
    }

    fn record_fault(&self, fingerprint: u64, now: Instant) {
        let mut map_entries = self.map_entries.lock().expect("poison map lock");
        if map_entries.len() >= Self::ENTRIES_PRUNE_AT {
            let window = self.window;
            map_entries.retain(|_, suspect| !suspect.is_expired(now, window));
        }
        let suspect = map_entries
            .entry(fingerprint)
            .and_modify(|suspect| {
                if suspect.is_expired(now, self.window) {
                    *suspect = Suspect::first(now);
                } else {
                    suspect.num_failures += 1;
                }
            })
            .or_insert_with(|| Suspect::first(now));
        if suspect.num_failures >= Self::FAILURES_TO_POISON {
            suspect.poisoned_until = Some(now + self.window);
            tracing::warn!(
                fingerprint,
                failures = suspect.num_failures,
                "request poisoned: refused for {}s",
                self.window.as_secs()
            );
        }
    }
}

impl Suspect {
    fn first(now: Instant) -> Self {
        Self {
            num_failures: 1,
            first_failed_at: now,
            poisoned_until: None,
        }
    }

    /// Whether the suspect's window and any refusal are over.
    fn is_expired(&self, now: Instant, window: Duration) -> bool {
        let is_refused = self.poisoned_until.is_some_and(|until| now < until);
        !is_refused && now.duration_since(self.first_failed_at) >= window
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;
    use http_body_util::BodyExt;
    use serde_json::Value;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tower::ServiceExt;

    const PATH_CHAT: &str = "/v1/chat/completions";
    const WINDOW: Duration = Duration::from_secs(60);

    /// A router that answers 500 to the body `bad` and 200 otherwise, counting calls.
    fn router(calls: Arc<AtomicUsize>) -> axum::Router {
        let guard = PoisonGuard::new(ApiSurface::default(), WINDOW, 1 << 20);
        axum::Router::new()
            .route(
                PATH_CHAT,
                post(move |body: String| {
                    let calls = Arc::clone(&calls);
                    async move {
                        calls.fetch_add(1, Ordering::Relaxed);
                        if body == "bad" {
                            StatusCode::INTERNAL_SERVER_ERROR
                        } else {
                            StatusCode::OK
                        }
                    }
                }),
            )
            .layer(axum::middleware::from_fn_with_state(
                Arc::new(guard),
                PoisonGuard::middleware,
            ))
    }

    async fn call(router: &axum::Router, body: &'static str) -> (StatusCode, Value) {
        let request = Request::post(PATH_CHAT).body(Body::from(body)).unwrap();
        let response = router.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    #[tokio::test(start_paused = true)]
    async fn second_fault_poisons_the_body_for_the_window() {
        let calls = Arc::new(AtomicUsize::new(0));
        let router = router(Arc::clone(&calls));
        for _ in 0..2 {
            assert_eq!(
                call(&router, "bad").await.0,
                StatusCode::INTERNAL_SERVER_ERROR
            );
        }
        let (status, body) = call(&router, "bad").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"]["message"], PoisonGuard::MESSAGE_POISON);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(call(&router, "good").await.0, StatusCode::OK);

        tokio::time::advance(WINDOW).await;
        assert_eq!(
            call(&router, "bad").await.0,
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(calls.load(Ordering::Relaxed), 4);
    }

    #[tokio::test(start_paused = true)]
    async fn faults_further_apart_than_the_window_do_not_poison() {
        let calls = Arc::new(AtomicUsize::new(0));
        let router = router(Arc::clone(&calls));
        assert_eq!(
            call(&router, "bad").await.0,
            StatusCode::INTERNAL_SERVER_ERROR
        );
        tokio::time::advance(WINDOW).await;
        // The window restarts: this fault is the first of a new window, so the
        // next try still reaches a worker and only its fault poisons the body.
        assert_eq!(
            call(&router, "bad").await.0,
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(
            call(&router, "bad").await.0,
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(
            call(&router, "bad").await.0,
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(calls.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn load_shedding_is_not_a_fault() {
        assert!(PoisonGuard::is_fault(StatusCode::INTERNAL_SERVER_ERROR));
        assert!(PoisonGuard::is_fault(StatusCode::BAD_GATEWAY));
        assert!(!PoisonGuard::is_fault(StatusCode::SERVICE_UNAVAILABLE));
        assert!(!PoisonGuard::is_fault(
            super::super::error::overload_status_code()
        ));
        assert!(!PoisonGuard::is_fault(StatusCode::BAD_REQUEST));
    }
}
