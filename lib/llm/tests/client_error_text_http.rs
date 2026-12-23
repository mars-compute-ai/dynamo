// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The text of client errors through the real HTTP routes and error envelope:
//! an unknown model names the served one, and an engine's refusal keeps its
//! message.

use dynamo_runtime::config::environment_names::llm::DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS;
use dynamo_runtime::error::{DynamoError, ErrorClass};
use reqwest::StatusCode;
use serde_json::{Value, json};
use serial_test::serial;

#[allow(dead_code)]
#[path = "common/http_harness.rs"]
mod http_harness;
#[path = "common/ports.rs"]
mod ports;
#[allow(dead_code)]
#[path = "common/scripted_chat_engine.rs"]
mod scripted_chat_engine;

use http_harness::{HarnessService, MODEL};

const ENV: [(&str, Option<&str>); 2] = [
    (DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("0")),
    ("DYN_HTTP_ERROR_ENVELOPE", Some("1")),
];
const MODEL_UNKNOWN: &str = "gpt-unknown";
const ENGINE_MESSAGE: &str = "min_tokens (999999) must be at most max_new_tokens(131072).";

async fn post(svc: &HarnessService, path: &str, body: Value) -> (StatusCode, Value) {
    let response = svc
        .client
        .post(format!("{}{path}", svc.base_url))
        .json(&body)
        .send()
        .await
        .unwrap();
    let status = response.status();
    (status, response.json().await.unwrap())
}

fn chat(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
}

/// An unknown model is a 404 that names the served model and blames `model`,
/// in each protocol's envelope (R4).
#[tokio::test]
#[serial]
async fn unknown_model_names_the_served_model() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let expected =
            format!("The model '{MODEL_UNKNOWN}' does not exist. Served model: {MODEL}.");

        let (status, answer) = post(&svc, "/v1/chat/completions", chat(MODEL_UNKNOWN)).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(answer["error"]["message"], expected, "{answer}");
        assert_eq!(answer["error"]["param"], "model");
        assert_eq!(answer["error"]["type"], "NotFoundError");

        let (status, answer) = post(&svc, "/v1/messages", chat(MODEL_UNKNOWN)).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(answer["type"], "error");
        assert_eq!(answer["error"]["type"], "not_found_error");
        assert_eq!(answer["error"]["message"], expected, "{answer}");

        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

/// An engine's refusal reaches the client with the engine's own text, as the
/// worker states it in the error's public message.
#[tokio::test]
#[serial]
async fn engine_refusal_keeps_its_message() {
    temp_env::async_with_vars(ENV, async {
        for path in ["/v1/chat/completions", "/v1/messages"] {
            let error = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .message(ENGINE_MESSAGE)
                .public_message(ENGINE_MESSAGE)
                .build();
            let svc = HarnessService::start_with_generate_error(error).await;
            let (status, answer) = post(&svc, path, chat(MODEL)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {answer}");
            assert_eq!(
                answer["error"]["message"], ENGINE_MESSAGE,
                "{path}: {answer}"
            );
            svc.shutdown().await;
        }
    })
    .await;
}

/// Stateful Responses and malformed tools or calls are refused before any
/// engine sees them, with the replaced front's texts and the field blamed (R15).
#[tokio::test]
#[serial]
async fn responses_entrance_blames_the_field() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let stateful = "Stateful Responses are not offered by this service (previous_response_id, \
                        conversation, retrieving or deleting stored responses). Send the full \
                        conversation in 'input'; store=true is accepted but nothing is stored.";
        for (body, param, message) in [
            (
                json!({"model": MODEL, "input": "hi", "previous_response_id": "resp_1"}),
                "previous_response_id",
                stateful.to_string(),
            ),
            (
                json!({"model": MODEL, "input": "hi", "tools": [
                    {"type": "function", "name": "9lives", "parameters": {"type": "object"}}
                ]}),
                "tools[0].name",
                "'tools[0].name' must start with a letter and contain only letters, digits, \
                 '_' or '-' (at most 128 characters), got '9lives'."
                    .to_string(),
            ),
            (
                json!({"model": MODEL, "input": [
                    {"type": "function_call", "call_id": "c1", "name": "", "arguments": "{}"}
                ]}),
                "input[0].name",
                "'input[0].name' is required for a function_call item and must be a non-empty \
                 string, got ''."
                    .to_string(),
            ),
            (
                json!({"model": MODEL, "input": [
                    {"type": "function_call", "call_id": "c1", "name": "f", "arguments": {}}
                ]}),
                "input[0].arguments",
                "'input[0].arguments' must be a JSON-encoded string, got dict.".to_string(),
            ),
        ] {
            let (status, answer) = post(&svc, "/v1/responses", body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{answer}");
            assert_eq!(answer["error"]["message"], message, "{answer}");
            assert_eq!(answer["error"]["param"], param, "{answer}");
        }
        for request in [
            svc.client
                .get(format!("{}/v1/responses/resp_1", svc.base_url)),
            svc.client
                .delete(format!("{}/v1/responses/resp_1", svc.base_url)),
            svc.client
                .get(format!("{}/v1/responses/resp_1/input_items", svc.base_url)),
        ] {
            let response = request.send().await.unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let answer: Value = response.json().await.unwrap();
            assert_eq!(answer["error"]["message"], stateful, "{answer}");
            assert_eq!(answer["error"]["param"], "response_id", "{answer}");
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}
