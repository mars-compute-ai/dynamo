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
//! until the SSE frame is written. A choice's `usage`, which a chat processor
//! puts on a Kimi-K3 end frame, travels the same way under
//! [`InternalContent::NVEXT_USAGE`].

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
    /// Member of a stream choice, carrying the choice's usage on its end frame
    /// (the Kimi-K3 stream specification's `choices[0].usage`).
    pub const FIELD_USAGE: &str = "usage";
    /// The `nvext` key carrying [`Self::FIELD_USAGE`].
    pub const NVEXT_USAGE: &str = "choice_usage";
    /// The choice members the typed stream choice has no place for, each with
    /// the `nvext` key that carries it.
    pub const LIST_CARRIED: &[(&str, &str)] = &[
        (Self::FIELD, Self::FIELD),
        (Self::FIELD_USAGE, Self::NVEXT_USAGE),
    ];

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

    /// Move each carried member of a chunk's choices (see [`Self::LIST_CARRIED`])
    /// into its `nvext`, keyed by the choice's index, so the typed chunk keeps it.
    pub fn stash(chunk: &mut Map<String, Value>) {
        let mut map_stashed = Map::new();
        if let Some(Value::Array(list_choices)) = chunk.get_mut("choices") {
            for choice in list_choices.iter_mut().filter_map(Value::as_object_mut) {
                let index = choice
                    .get("index")
                    .and_then(Value::as_u64)
                    .unwrap_or_default()
                    .to_string();
                for (member, key) in Self::LIST_CARRIED {
                    let Some(value) = choice.remove(*member) else {
                        continue;
                    };
                    if let Value::Object(map_by_index) = map_stashed
                        .entry(*key)
                        .or_insert_with(|| Value::Object(Map::new()))
                    {
                        map_by_index.insert(index.clone(), value);
                    }
                }
            }
        }
        if map_stashed.is_empty() {
            return;
        }
        let nvext = chunk
            .entry("nvext")
            .or_insert_with(|| Value::Object(Map::new()));
        if !nvext.is_object() {
            *nvext = Value::Object(Map::new());
        }
        if let Value::Object(nvext) = nvext {
            nvext.extend(map_stashed);
        }
    }

    /// Take the stashed members out of a typed chunk, dropping its `nvext`
    /// when nothing else is in it.
    ///
    /// # Returns
    ///
    /// Per carried choice member, its values keyed by choice index; `None`
    /// when the chunk stashed none.
    pub fn take(response: &mut NvCreateChatCompletionStreamResponse) -> Option<Map<String, Value>> {
        let Some(Value::Object(nvext)) = response.nvext.as_mut() else {
            return None;
        };
        let mut map_taken = Map::new();
        for (member, key) in Self::LIST_CARRIED {
            if let Some(Value::Object(map_by_index)) = nvext.remove(*key) {
                map_taken.insert(member.to_string(), Value::Object(map_by_index));
            }
        }
        if nvext.is_empty() {
            response.nvext = None;
        }
        (!map_taken.is_empty()).then_some(map_taken)
    }

    /// Put taken members back on the choices of a serialized chunk.
    pub fn restore(chunk: &mut Value, mut map_taken: Map<String, Value>) {
        let Some(Value::Array(list_choices)) = chunk.get_mut("choices") else {
            return;
        };
        for choice in list_choices.iter_mut().filter_map(Value::as_object_mut) {
            let index = choice
                .get("index")
                .and_then(Value::as_u64)
                .unwrap_or_default()
                .to_string();
            for (member, map_by_index) in map_taken.iter_mut() {
                if let Some(value) = map_by_index
                    .as_object_mut()
                    .and_then(|map_by_index| map_by_index.remove(&index))
                {
                    choice.insert(member.clone(), value);
                }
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
    fn choice_usage_survives_the_typed_chunk() {
        let mut original = chunk();
        let usage = json!({"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11});
        original["choices"][0]["usage"] = usage.clone();
        original["choices"][0]["delta"] = json!({});
        original["choices"][0]["finish_reason"] = json!("stop");
        let Value::Object(mut map) = original.clone() else {
            panic!("chunk is an object");
        };
        InternalContent::stash(&mut map);
        assert!(map["choices"][0].get(InternalContent::FIELD_USAGE).is_none());
        let mut typed: NvCreateChatCompletionStreamResponse =
            serde_json::from_value(Value::Object(map)).expect("typed chunk");
        let taken = InternalContent::take(&mut typed).expect("stashed members");
        assert!(typed.nvext.is_none());
        let mut out = serde_json::to_value(&typed).expect("serialized chunk");
        InternalContent::restore(&mut out, taken);
        assert_eq!(out["choices"][0][InternalContent::FIELD_USAGE], usage);
        assert_eq!(
            out["choices"][0][InternalContent::FIELD],
            original["choices"][0][InternalContent::FIELD]
        );
        assert!(out.get("usage").is_none());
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
