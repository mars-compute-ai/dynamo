// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Carrier for a streamed Chat choice's `internal_content`: the generated
//! tokens behind each SSE frame, which a chat processor adds when the request
//! sets `stream_options.include_internal_content`.
//!
//! The typed stream options and stream choice have no such members, so the
//! option travels in the request context and is written back into the chat
//! processor's request, and each choice's `internal_content` travels in the
//! chunk's `nvext` under [`InternalContent::FIELD`], keyed by choice index,
//! until the SSE frame is written.

use serde::Deserialize;
use serde_json::{Map, Value};

use super::chat_completions::NvCreateChatCompletionStreamResponse;

/// The `internal_content` carrier; see the module docs.
pub struct InternalContent;

/// The members of a Chat request body that ask for internal content.
#[derive(Deserialize)]
struct InternalContentProbe {
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptionsProbe>,
}

#[derive(Deserialize)]
struct StreamOptionsProbe {
    #[serde(default)]
    include_internal_content: Option<bool>,
}

impl InternalContent {
    /// Member of a stream choice, and of a chunk's `nvext`, carrying it.
    pub const FIELD: &str = "internal_content";
    /// Request member holding [`Self::STREAM_OPTION`].
    pub const STREAM_OPTIONS: &str = "stream_options";
    /// Stream option that asks for it.
    pub const STREAM_OPTION: &str = "include_internal_content";
    /// Request-context key marking a request that asks for it.
    pub const CONTEXT_KEY: &str = "include_internal_content";

    /// Whether a raw Chat request body asks for internal content: a streamed
    /// request whose `stream_options.include_internal_content` is `true`.
    pub fn is_requested(body: &[u8]) -> bool {
        serde_json::from_slice::<InternalContentProbe>(body).is_ok_and(|probe| {
            probe.stream == Some(true)
                && probe
                    .stream_options
                    .and_then(|options| options.include_internal_content)
                    == Some(true)
        })
    }

    /// Move each choice's `internal_content` of a chunk into its `nvext`,
    /// keyed by the choice's index, so the typed chunk keeps it.
    pub fn stash(chunk: &mut Map<String, Value>) {
        let mut map_by_index = Map::new();
        if let Some(Value::Array(list_choices)) = chunk.get_mut("choices") {
            for choice in list_choices.iter_mut().filter_map(Value::as_object_mut) {
                let Some(internal) = choice.remove(Self::FIELD) else {
                    continue;
                };
                let index = choice
                    .get("index")
                    .and_then(Value::as_u64)
                    .unwrap_or_default();
                map_by_index.insert(index.to_string(), internal);
            }
        }
        if map_by_index.is_empty() {
            return;
        }
        let nvext = chunk
            .entry("nvext")
            .or_insert_with(|| Value::Object(Map::new()));
        if !nvext.is_object() {
            *nvext = Value::Object(Map::new());
        }
        if let Value::Object(nvext) = nvext {
            nvext.insert(Self::FIELD.to_string(), Value::Object(map_by_index));
        }
    }

    /// Take the stashed internal content out of a typed chunk, dropping its
    /// `nvext` when nothing else is in it.
    pub fn take(response: &mut NvCreateChatCompletionStreamResponse) -> Option<Map<String, Value>> {
        let Some(Value::Object(nvext)) = response.nvext.as_mut() else {
            return None;
        };
        let stashed = nvext.remove(Self::FIELD);
        if nvext.is_empty() {
            response.nvext = None;
        }
        match stashed {
            Some(Value::Object(map_by_index)) => Some(map_by_index),
            _ => None,
        }
    }

    /// Put taken internal content back on the choices of a serialized chunk.
    pub fn restore(chunk: &mut Value, mut map_by_index: Map<String, Value>) {
        let Some(Value::Array(list_choices)) = chunk.get_mut("choices") else {
            return;
        };
        for choice in list_choices.iter_mut().filter_map(Value::as_object_mut) {
            let index = choice
                .get("index")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            if let Some(internal) = map_by_index.remove(&index.to_string()) {
                choice.insert(Self::FIELD.to_string(), internal);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chunk() -> Value {
        json!({
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "kimi-k3.1-pro",
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": "hi"},
                "finish_reason": null,
                "internal_content": [{"token_ids": [163587, 12092], "logprobs": [-9999.0, -0.5]}],
            }],
        })
    }

    #[test]
    fn only_streamed_requests_with_the_option_ask() {
        let is_requested =
            |value: Value| InternalContent::is_requested(value.to_string().as_bytes());
        assert!(is_requested(
            json!({"stream": true, "stream_options": {"include_internal_content": true}})
        ));
        assert!(!is_requested(
            json!({"stream": false, "stream_options": {"include_internal_content": true}})
        ));
        assert!(!is_requested(
            json!({"stream": true, "stream_options": {"include_usage": true}})
        ));
        assert!(!is_requested(
            json!({"stream": true, "stream_options": null})
        ));
        assert!(!is_requested(
            json!({"stream": true, "stream_options": {"include_internal_content": "yes"}})
        ));
        assert!(!InternalContent::is_requested(b"not json"));
    }

    #[test]
    fn internal_content_survives_the_typed_chunk() {
        let original = chunk();
        let Value::Object(mut map) = original.clone() else {
            panic!("chunk is an object");
        };
        InternalContent::stash(&mut map);
        assert!(map["choices"][0].get(InternalContent::FIELD).is_none());
        let mut typed: NvCreateChatCompletionStreamResponse =
            serde_json::from_value(Value::Object(map)).expect("typed chunk");
        let taken = InternalContent::take(&mut typed).expect("stashed content");
        assert!(typed.nvext.is_none());
        let mut out = serde_json::to_value(&typed).expect("serialized chunk");
        assert!(out.get("nvext").is_none());
        InternalContent::restore(&mut out, taken);
        assert_eq!(
            out["choices"][0][InternalContent::FIELD],
            original["choices"][0][InternalContent::FIELD]
        );
    }

    #[test]
    fn chunks_without_internal_content_are_unchanged() {
        let mut value = chunk();
        if let Some(choice) = value["choices"][0].as_object_mut() {
            choice.remove(InternalContent::FIELD);
        }
        let Value::Object(mut map) = value.clone() else {
            panic!("chunk is an object");
        };
        InternalContent::stash(&mut map);
        assert_eq!(Value::Object(map), value);
        let mut typed: NvCreateChatCompletionStreamResponse =
            serde_json::from_value(value).expect("typed chunk");
        typed.nvext = Some(json!({"worker_id": 3}));
        assert!(InternalContent::take(&mut typed).is_none());
        assert_eq!(typed.nvext, Some(json!({"worker_id": 3})));
    }
}
