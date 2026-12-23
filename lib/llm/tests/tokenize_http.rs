// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang's `/tokenize` and `/detokenize` through the real HTTP routes.

use std::path::Path;
use std::sync::Arc;

use dynamo_llm::model_card::ModelDeploymentCard;
use dynamo_llm::protocols::Annotated;
use dynamo_runtime::config::environment_names::llm::DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS;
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
use scripted_chat_engine::{Script, ScriptedChatEngine};

const ENV: [(&str, Option<&str>); 1] = [(DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("0"))];
const LIST_PROMPT_IDS: [u32; 5] = [11, 12, 13, 14, 15];
const TOKENIZER_MODEL: &str = "tests/data/sample-models/TinyLlama_v1.1";

/// The one chunk a render-only chat processor answers with.
fn rendered() -> Script {
    vec![Annotated::from_data(
        serde_json::from_value(json!({
            "id": "chatcmpl-tokenize", "object": "chat.completion.chunk", "created": 1,
            "model": MODEL,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                "finish_reason": "length", "logprobs": null}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 0, "total_tokens": 2},
            "nvext": {"prompt_token_ids": LIST_PROMPT_IDS},
        }))
        .unwrap(),
    )]
}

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

async fn start_with_tokenizer(scripts: Vec<Script>) -> HarnessService {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(TOKENIZER_MODEL);
    let card = ModelDeploymentCard::load_from_disk(path, None).unwrap();
    let engine = Arc::new(ScriptedChatEngine::new(scripts.into_iter().map(Ok)));
    HarnessService::start_with_engine_and_card(engine, card).await
}

#[tokio::test]
#[serial]
async fn messages_tokenize_to_the_prompt_the_chat_engine_renders() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([rendered(), rendered()]).await;
        let tools = json!([{"type": "function", "function": {"name": "lookup",
            "parameters": {"type": "object", "properties": {}}}}]);
        for path in ["/tokenize", "/v1/tokenize"] {
            let (status, body) = post(
                &svc,
                path,
                json!({
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": tools,
                    "reasoning_effort": "low",
                    "add_special_tokens": false,
                }),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            assert_eq!(body["tokens"], json!(LIST_PROMPT_IDS));
            assert_eq!(body["count"], LIST_PROMPT_IDS.len());
            assert!(body["max_model_len"].is_u64());
        }
        let list_requests = svc.engine.take_requests().await;
        assert_eq!(list_requests.len(), 2);
        let request = serde_json::to_value(&list_requests[0]).unwrap();
        assert_eq!(request["max_tokens"], 1);
        assert_eq!(request["stream"], false);
        assert_eq!(request["reasoning_effort"], "low");
        assert_eq!(request["tools"][0]["function"]["name"], "lookup");
        assert_eq!(
            request["nvext"]["extra_fields"],
            json!(["prompt_token_ids"])
        );
        assert!(request.get("add_special_tokens").is_none());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn tokenize_refuses_what_sglang_refuses() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let messages = json!([{"role": "user", "content": "hi"}]);
        for (body, message) in [
            (
                json!({"model": MODEL}),
                "Exactly one of 'prompt' or 'messages' must be provided.",
            ),
            (
                json!({"model": MODEL, "prompt": "hi", "messages": messages}),
                "Exactly one of 'prompt' or 'messages' must be provided.",
            ),
            (
                json!({"model": MODEL, "messages": messages, "add_generation_prompt": true}),
                "add_generation_prompt is supported only with a Jinja chat template.",
            ),
        ] {
            let (status, answer) = post(&svc, "/tokenize", body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(answer["message"], message, "{answer}");
        }
        let (status, _) = post(
            &svc,
            "/tokenize",
            json!({"model": "other", "messages": messages}),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn texts_round_trip_through_the_model_tokenizer() {
    temp_env::async_with_vars(ENV, async {
        let svc = start_with_tokenizer(Vec::new()).await;
        let (status, one) = post(&svc, "/tokenize", json!({"prompt": "hello world"})).await;
        assert_eq!(status, StatusCode::OK, "{one}");
        let count = one["count"].as_u64().unwrap();
        assert!(count > 0);
        assert_eq!(one["tokens"].as_array().unwrap().len() as u64, count);

        let (status, batch) = post(
            &svc,
            "/tokenize",
            json!({"model": MODEL, "prompt": ["hello world", "hi"]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{batch}");
        assert_eq!(batch["tokens"][0], one["tokens"]);
        assert_eq!(batch["count"][0], count);

        let (status, text) = post(
            &svc,
            "/detokenize",
            json!({"model": MODEL, "tokens": one["tokens"]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(text["text"], "hello world");

        let (status, texts) = post(
            &svc,
            "/v1/detokenize",
            json!({"tokens": [one["tokens"], []]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{texts}");
        assert_eq!(texts["text"], json!(["hello world", ""]));
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}
