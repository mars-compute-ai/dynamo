// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_protocols::types::responses::ResponseUsage;
use serde::Deserialize;
use serde_json::{Map, Value, json};

/// The prompt-cache lifetime a request asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheTtl {
    /// `5m`, the default.
    FiveMinutes,
    /// `1h`.
    OneHour,
}

impl CacheTtl {
    /// Wire spelling of [`CacheTtl::FiveMinutes`].
    pub const TTL_FIVE_MINUTES: &str = "5m";
    /// Wire spelling of [`CacheTtl::OneHour`].
    pub const TTL_ONE_HOUR: &str = "1h";

    /// The lifetime a wire value names; anything but `1h` is the default.
    pub fn from_wire(value: Option<&str>) -> Self {
        match value {
            Some(Self::TTL_ONE_HOUR) => Self::OneHour,
            _ => Self::FiveMinutes,
        }
    }
}

/// Prompt-cache write metering for requests that ask for caching (MC-38/39),
/// as Kimi-K3.1-Pro's vendor API states it: the new full cache blocks past
/// what the request read, the generation stub counted as model input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheMeter {
    ttl: CacheTtl,
}

impl CacheMeter {
    /// Tokens of the assistant generation stub, model input usage leaves out.
    const STUB_TOKENS: u64 = 3;
    /// Tokens of one prefix-cache block.
    const CACHE_BLOCK_TOKENS: u64 = 256;
    /// Key of a cache directive in a Messages request.
    const KEY_CACHE_CONTROL: &str = "cache_control";
    /// Key of a directive's lifetime.
    const KEY_TTL: &str = "ttl";
    /// Request-context key the HTTP handler stores a Messages meter under.
    pub const CONTEXT_KEY: &str = "dynamo.cache_meter";

    /// A meter for the lifetime asked for.
    pub fn new(ttl: CacheTtl) -> Self {
        Self { ttl }
    }

    /// The meter of a Messages request: any `cache_control` anywhere in the
    /// body asks for caching, with the longest lifetime stated (`1h` beats
    /// `5m`, the default).
    ///
    /// # Returns
    ///
    /// The meter, or `None` when the request asks for no caching.
    pub fn of_messages_request(body: &Value) -> Option<Self> {
        let list_controls = Self::cache_controls(body);
        if list_controls.is_empty() {
            return None;
        }
        let is_one_hour = list_controls.iter().any(|control| {
            CacheTtl::from_wire(control.get(Self::KEY_TTL).and_then(Value::as_str))
                == CacheTtl::OneHour
        });
        Some(Self::new(if is_one_hour {
            CacheTtl::OneHour
        } else {
            CacheTtl::FiveMinutes
        }))
    }

    /// Every `cache_control` value in a body, in document order, with its
    /// dotted location (`messages.0.content.1.cache_control`).
    pub fn cache_control_locations(body: &Value) -> Vec<(String, &Value)> {
        let mut list_found = Vec::new();
        let mut list_pending = vec![(String::new(), body)];
        while let Some((location, value)) = list_pending.pop() {
            let list_children: Vec<(String, &Value)> = match value {
                Value::Object(map) => map
                    .iter()
                    .filter_map(|(key, child)| {
                        let child_location = Self::join(&location, key);
                        if key == Self::KEY_CACHE_CONTROL {
                            list_found.push((child_location, child));
                            None
                        } else {
                            Some((child_location, child))
                        }
                    })
                    .collect(),
                Value::Array(list_values) => list_values
                    .iter()
                    .enumerate()
                    .map(|(index, child)| (Self::join(&location, &index.to_string()), child))
                    .collect(),
                _ => Vec::new(),
            };
            list_pending.extend(list_children.into_iter().rev());
        }
        list_found
    }

    fn cache_controls(body: &Value) -> Vec<&Map<String, Value>> {
        Self::cache_control_locations(body)
            .into_iter()
            .filter_map(|(_, control)| control.as_object())
            .collect()
    }

    fn join(location: &str, key: &str) -> String {
        if location.is_empty() {
            key.to_owned()
        } else {
            format!("{location}.{key}")
        }
    }

    /// Tokens a request writes to the prefix cache.
    ///
    /// # Arguments
    ///
    /// * `prompt_tokens` - the billed prompt, cached tokens included
    /// * `cached_tokens` - the prompt tokens read from the cache
    pub fn written(prompt_tokens: u64, cached_tokens: u64) -> u64 {
        let total = prompt_tokens + Self::STUB_TOKENS;
        (total / Self::CACHE_BLOCK_TOKENS * Self::CACHE_BLOCK_TOKENS).saturating_sub(cached_tokens)
    }

    /// Meter a Messages `usage` object in place: `cache_creation_input_tokens`
    /// and `cache_creation` by lifetime state the written tokens;
    /// `input_tokens` is unchanged.
    pub fn meter_messages_usage(&self, usage: &mut Map<String, Value>) {
        let count = |name: &str| usage.get(name).and_then(Value::as_u64).unwrap_or(0);
        let cached = count("cache_read_input_tokens");
        let prompt = count("input_tokens") + cached + count("cache_creation_input_tokens");
        let written = Self::written(prompt, cached);
        let by_ttl = |ttl: CacheTtl| if self.ttl == ttl { written } else { 0 };
        usage.insert("cache_creation_input_tokens".into(), json!(written));
        usage.insert(
            "cache_creation".into(),
            json!({
                "ephemeral_5m_input_tokens": by_ttl(CacheTtl::FiveMinutes),
                "ephemeral_1h_input_tokens": by_ttl(CacheTtl::OneHour),
            }),
        );
    }

    /// Meter a Responses usage in place:
    /// `input_tokens_details.cache_write_tokens` states the written tokens.
    pub fn meter_responses_usage(usage: &mut ResponseUsage) {
        let written = Self::written(
            u64::from(usage.input_tokens),
            u64::from(usage.input_tokens_details.cached_tokens),
        );
        usage.input_tokens_details.cache_write_tokens =
            Some(i64::try_from(written).unwrap_or(i64::MAX));
    }
}

/// A Responses request's `prompt_cache_options` as the client sent it: it
/// asks for cache-write metering and is echoed on the response object.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptCacheOptions {
    value: Value,
}

impl PromptCacheOptions {
    /// Request-context key the HTTP handler stores the options under.
    pub const CONTEXT_KEY: &str = "dynamo.prompt_cache_options";

    /// The options of a Responses request body, when it states them as an
    /// object. The typed request model leaves the field out.
    pub fn from_body(body: &[u8]) -> Option<Self> {
        #[derive(Deserialize)]
        struct Probe {
            #[serde(default)]
            prompt_cache_options: Option<Value>,
        }
        serde_json::from_slice::<Probe>(body)
            .ok()?
            .prompt_cache_options
            .filter(Value::is_object)
            .map(|value| Self { value })
    }

    /// The options as sent, for the response echo.
    pub fn value(&self) -> &Value {
        &self.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_counts_full_blocks_past_the_cached_prefix() {
        assert_eq!(CacheMeter::written(250, 0), 0);
        assert_eq!(CacheMeter::written(253, 0), 256);
        assert_eq!(CacheMeter::written(1000, 512), 256);
        assert_eq!(CacheMeter::written(1000, 900), 0);
    }

    #[test]
    fn messages_ttl_is_the_longest_stated() {
        let body = json!({
            "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "a", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
            ]}],
        });
        assert_eq!(
            CacheMeter::of_messages_request(&body),
            Some(CacheMeter::new(CacheTtl::OneHour))
        );
        let body = json!({"tools": [{"name": "t", "cache_control": {"type": "ephemeral"}}]});
        assert_eq!(
            CacheMeter::of_messages_request(&body),
            Some(CacheMeter::new(CacheTtl::FiveMinutes))
        );
        assert_eq!(
            CacheMeter::of_messages_request(&json!({"messages": []})),
            None
        );
    }

    #[test]
    fn cache_controls_are_found_in_document_order_with_their_location() {
        let body = json!({
            "system": [{"cache_control": 1}],
            "messages": [{"content": [{"text": "a"}, {"cache_control": 2}]}],
        });
        let list_locations: Vec<String> = CacheMeter::cache_control_locations(&body)
            .into_iter()
            .map(|(location, _)| location)
            .collect();
        assert_eq!(
            list_locations,
            [
                "system.0.cache_control",
                "messages.0.content.1.cache_control"
            ]
        );
    }

    #[test]
    fn messages_usage_states_the_write_by_lifetime() {
        let mut usage = json!({
            "input_tokens": 300, "output_tokens": 5,
            "cache_read_input_tokens": 200, "cache_creation_input_tokens": 0,
        });
        let usage_map = usage.as_object_mut().unwrap();
        CacheMeter::new(CacheTtl::OneHour).meter_messages_usage(usage_map);
        assert_eq!(usage["input_tokens"], 300);
        // floor((500 + 3) / 256) * 256 - 200
        assert_eq!(usage["cache_creation_input_tokens"], 56);
        assert_eq!(
            usage["cache_creation"],
            json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 56})
        );
    }

    #[test]
    fn responses_usage_states_the_write() {
        let mut usage: ResponseUsage = serde_json::from_value(json!({
            "input_tokens": 600, "input_tokens_details": {"cached_tokens": 256},
            "output_tokens": 1, "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 601,
        }))
        .unwrap();
        CacheMeter::meter_responses_usage(&mut usage);
        assert_eq!(usage.input_tokens_details.cache_write_tokens, Some(256));
        assert_eq!(usage.input_tokens_details.cached_tokens, 256);
    }

    #[test]
    fn prompt_cache_options_are_read_only_as_an_object() {
        let options =
            PromptCacheOptions::from_body(br#"{"input":"hi","prompt_cache_options":{"ttl":"1h"}}"#);
        assert_eq!(options.unwrap().value(), &json!({"ttl": "1h"}));
        assert!(PromptCacheOptions::from_body(br#"{"prompt_cache_options":null}"#).is_none());
        assert!(PromptCacheOptions::from_body(br#"{"input":"hi"}"#).is_none());
    }
}
