// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A session id derived from the start of a request's conversation.
//!
//! Every turn of one conversation repeats its start, so hashing that start gives each turn the
//! same id, and session affinity keeps the conversation on the worker whose prefix cache holds it.
//! Clients that send a session header keep their own id; this is the fallback for the rest.
//!
//! The rules and the output are those of the K3 outer front's `SessionKey.derive`: the same
//! fragments are taken from the raw request body, serialized the way Python's
//! `json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)` does, and hashed with
//! an empty workspace key, so a conversation keeps the id the front gave it.

use serde::Deserialize;
use serde_json::{Map, Value, value::RawValue};
use sha2::{Digest, Sha256};

/// Characters of a text kept in a fragment.
const TEXT_CHARS_MAX: usize = 16384;
/// Characters of a media URL or inline data kept in a fragment.
const MEDIA_CHARS_MAX: usize = 1024;
/// Token ids of a pre-tokenized completion prompt kept in a fragment.
const PROMPT_TOKENS_MAX: usize = 16384;
/// Hex digits of the session id.
const ID_HEX_CHARS: usize = 32;
/// Keys whose string value, or whose value's inner string, is a part's media.
const LIST_MEDIA_KEYS: [&str; 11] = [
    "image_url",
    "video_url",
    "input_audio",
    "file",
    "source",
    "image",
    "url",
    "data",
    "file_data",
    "file_id",
    "file_url",
];
/// Keys of a media object whose string value is the media.
const LIST_MEDIA_INNER_KEYS: [&str; 5] = ["url", "data", "file_data", "file_id", "file_url"];
/// Roles of the messages that may lead a chat before its first user message.
const LIST_LEADING_ROLES: [&str; 2] = ["system", "developer"];
const ROLE_USER: &str = "user";
/// Workspace key the hash is salted with: the gateway sends none.
const WORKSPACE_KEY: &str = "";

/// The API whose body a session id is derived from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionApi {
    /// `/v1/chat/completions`
    Chat,
    /// `/v1/messages`
    Messages,
    /// `/v1/responses`
    Responses,
    /// `/v1/completions`
    Completions,
}

/// The top-level fields a conversation start is taken from, left unparsed until needed.
#[derive(Deserialize)]
struct BodyFields<'a> {
    #[serde(borrow, default)]
    messages: Option<&'a RawValue>,
    #[serde(borrow, default)]
    system: Option<&'a RawValue>,
    #[serde(borrow, default)]
    instructions: Option<&'a RawValue>,
    #[serde(borrow, default)]
    input: Option<&'a RawValue>,
    #[serde(borrow, default)]
    prompt: Option<&'a RawValue>,
}

/// The session id of a request body.
///
/// Returns 32 hex digits, or `None` when the body is not a JSON object or has no conversation
/// start.
pub fn derive_session_id(api: SessionApi, body: &[u8]) -> Option<String> {
    let fields: BodyFields = serde_json::from_slice(body).ok()?;
    let list_fragments = match api {
        SessionApi::Chat => chat_start(&parse_list(fields.messages)?)?,
        SessionApi::Messages => messages_start(fields.system, &parse_list(fields.messages)?)?,
        SessionApi::Responses => responses_start(fields.instructions, fields.input)?,
        SessionApi::Completions => completions_start(fields.prompt)?,
    };
    if list_fragments.is_empty() {
        return None;
    }
    let mut canonical = String::new();
    write_canonical(&Value::Array(list_fragments), &mut canonical);
    let mut hasher = Sha256::new();
    hasher.update(WORKSPACE_KEY.as_bytes());
    hasher.update([0u8]);
    hasher.update(canonical.as_bytes());
    let id: String = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Some(id[..ID_HEX_CHARS].to_owned())
}

/// The elements of a JSON array field, each still unparsed; `None` unless a non-empty array.
fn parse_list(raw: Option<&RawValue>) -> Option<Vec<&RawValue>> {
    let list: Vec<&RawValue> = serde_json::from_str(raw?.get()).ok()?;
    (!list.is_empty()).then_some(list)
}

fn parse(raw: Option<&RawValue>) -> Value {
    raw.and_then(|raw| serde_json::from_str(raw.get()).ok())
        .unwrap_or(Value::Null)
}

/// System and developer messages before the first user message, and that message.
fn chat_start(list_messages: &[&RawValue]) -> Option<Vec<Value>> {
    let mut list_fragments = Vec::new();
    for raw in list_messages {
        let message = parse(Some(raw));
        let Some(role) = message.as_object().map(|map| map.get("role")) else {
            break;
        };
        let role = role.and_then(Value::as_str);
        if role.is_some_and(|role| LIST_LEADING_ROLES.contains(&role)) {
            list_fragments.push(reduce_message(&message));
            continue;
        }
        if role == Some(ROLE_USER) {
            list_fragments.push(reduce_message(&message));
            return Some(list_fragments);
        }
        break;
    }
    Some(vec![reduce_message(&parse(list_messages.first().copied()))])
}

/// The top-level system prompt and the first message.
fn messages_start(system: Option<&RawValue>, list_messages: &[&RawValue]) -> Option<Vec<Value>> {
    Some(vec![
        reduce_content(&parse(system)),
        reduce_message(&parse(list_messages.first().copied())),
    ])
}

/// The instructions and the input up to its first user item.
fn responses_start(
    instructions: Option<&RawValue>,
    input: Option<&RawValue>,
) -> Option<Vec<Value>> {
    let instructions = reduce_content(&parse(instructions));
    let input = parse(input);
    if let Value::String(text) = &input {
        return Some(vec![
            instructions,
            reduce_content(&Value::String(text.clone())),
        ]);
    }
    let list_input = input.as_array().filter(|list| !list.is_empty())?;
    let mut list_fragments = vec![instructions];
    for item in list_input {
        list_fragments.push(reduce_message(item));
        if item.get("role").and_then(Value::as_str) == Some(ROLE_USER) {
            return Some(list_fragments);
        }
    }
    Some(vec![
        list_fragments.swap_remove(0),
        reduce_message(&list_input[0]),
    ])
}

/// The prompt, or the first prompt of a batch.
fn completions_start(prompt: Option<&RawValue>) -> Option<Vec<Value>> {
    let mut prompt = parse(prompt);
    if let Value::Array(list) = &prompt
        && let Some(first) = list.first()
        && !is_python_int(first)
    {
        prompt = first.clone();
    }
    match prompt {
        Value::String(_) => Some(vec![reduce_content(&prompt)]),
        Value::Array(list) if !list.is_empty() => Some(vec![Value::Array(
            list.into_iter().take(PROMPT_TOKENS_MAX).collect(),
        )]),
        _ => None,
    }
}

/// Whether Python sees the value as an `int` (JSON integers and booleans).
fn is_python_int(value: &Value) -> bool {
    match value {
        Value::Bool(_) => true,
        Value::Number(number) => number.is_i64() || number.is_u64(),
        _ => false,
    }
}

/// A message or input item reduced to its role and normalised content.
fn reduce_message(message: &Value) -> Value {
    let Some(map) = message.as_object() else {
        return reduce_content(message);
    };
    if !map.contains_key("role") && !map.contains_key("content") {
        return reduce_part(message);
    }
    let mut out = Map::new();
    out.insert(
        "role".into(),
        map.get("role").cloned().unwrap_or(Value::Null),
    );
    out.insert(
        "content".into(),
        reduce_content(map.get("content").unwrap_or(&Value::Null)),
    );
    Value::Object(out)
}

/// A content string truncated, or a content-part list with each part reduced.
fn reduce_content(content: &Value) -> Value {
    match content {
        Value::String(text) => Value::String(truncate(text, TEXT_CHARS_MAX)),
        Value::Array(list) => Value::Array(list.iter().map(reduce_part).collect()),
        Value::Null | Value::Bool(_) | Value::Number(_) => content.clone(),
        Value::Object(_) => reduce_part(content),
    }
}

/// One content part: text truncated, media reduced to its URL or data, else its keys.
fn reduce_part(part: &Value) -> Value {
    let map = match part {
        Value::String(text) => return Value::String(truncate(text, TEXT_CHARS_MAX)),
        Value::Object(map) => map,
        _ => return Value::Null,
    };
    let part_type = map.get("type").cloned().unwrap_or(Value::Null);
    let mut out = Map::new();
    out.insert("type".into(), part_type);
    if let Some(Value::String(text)) = map.get("text") {
        out.insert("text".into(), Value::String(truncate(text, TEXT_CHARS_MAX)));
    } else if let Some(media) = media(map) {
        out.insert(
            "media".into(),
            Value::String(truncate(media, MEDIA_CHARS_MAX)),
        );
    } else {
        let mut list_keys: Vec<&String> = map.keys().collect();
        list_keys.sort();
        out.insert(
            "keys".into(),
            Value::Array(
                list_keys
                    .into_iter()
                    .map(|key| Value::String(key.clone()))
                    .collect(),
            ),
        );
    }
    Value::Object(out)
}

/// The URL or inline data string of an image, file or other media part.
fn media(map: &Map<String, Value>) -> Option<&str> {
    for key in LIST_MEDIA_KEYS {
        match map.get(key) {
            Some(Value::String(value)) => return Some(value),
            Some(Value::Object(inner)) => {
                for inner_key in LIST_MEDIA_INNER_KEYS {
                    if let Some(Value::String(value)) = inner.get(inner_key) {
                        return Some(value);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// The first `max_chars` characters (Unicode scalar values, as Python slices a str).
fn truncate(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((end, _)) => text[..end].to_owned(),
        None => text.to_owned(),
    }
}

/// Python's `json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        Value::Number(number) => out.push_str(&number.to_string()),
        Value::String(text) => write_string(text, out),
        Value::Array(list) => {
            out.push('[');
            for (index, item) in list.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            // Rust orders strings by UTF-8 bytes, which is Python's code point order.
            let mut list_entries: Vec<(&String, &Value)> = map.iter().collect();
            list_entries.sort_by(|left, right| left.0.cmp(right.0));
            out.push('{');
            for (index, (key, item)) in list_entries.into_iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_string(key, out);
                out.push(':');
                write_canonical(item, out);
            }
            out.push('}');
        }
    }
}

/// A JSON string the way Python's encoder writes it with `ensure_ascii=False`.
fn write_string(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            ch if (ch as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", ch as u32)),
            ch => out.push(ch),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (api, body, id from the Python `SessionKey.derive`), generated by
    /// `tests/data/session_key/make_vectors.py`.
    const VECTORS: &str = include_str!("../../tests/data/session_key/vectors.json");

    fn api(name: &str) -> SessionApi {
        match name {
            "chat" => SessionApi::Chat,
            "messages" => SessionApi::Messages,
            "responses" => SessionApi::Responses,
            "completions" => SessionApi::Completions,
            other => panic!("unknown api {other}"),
        }
    }

    #[test]
    fn ids_match_the_python_front() {
        let list_cases: Vec<Value> = serde_json::from_str(VECTORS).unwrap();
        assert!(list_cases.len() > 10);
        for case in list_cases {
            let name = case["name"].as_str().unwrap();
            let body = case["body"].as_str().unwrap();
            let expected = case["id"].as_str().map(str::to_owned);
            assert_eq!(
                derive_session_id(api(case["api"].as_str().unwrap()), body.as_bytes()),
                expected,
                "case {name}"
            );
        }
    }

    #[test]
    fn turns_of_one_conversation_share_an_id() {
        let first = r#"{"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}]}"#;
        let later = r#"{"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"},
            {"role":"assistant","content":"hello"},{"role":"user","content":"and now?"}]}"#;
        let id = derive_session_id(SessionApi::Chat, first.as_bytes()).unwrap();
        assert_eq!(id.len(), ID_HEX_CHARS);
        assert_eq!(
            derive_session_id(SessionApi::Chat, later.as_bytes()),
            Some(id)
        );
    }

    #[test]
    fn a_body_without_a_conversation_start_has_no_id() {
        for body in [
            r#"{"messages":[]}"#,
            r#"{"model":"m"}"#,
            "[1,2]",
            "not json",
        ] {
            assert_eq!(
                derive_session_id(SessionApi::Chat, body.as_bytes()),
                None,
                "{body}"
            );
        }
        assert_eq!(
            derive_session_id(SessionApi::Responses, br#"{"input":[]}"#),
            None
        );
        assert_eq!(
            derive_session_id(SessionApi::Completions, br#"{"prompt":[]}"#),
            None
        );
    }
}
