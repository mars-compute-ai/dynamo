// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `signature` of a Messages `thinking` block: base64 of the SHA-256 of
//! the block's thinking text, as Kimi-K3.1-Pro's vendor API states it.
//! Incoming signatures are never checked.

use base64::Engine as _;
use sha2::{Digest, Sha256};

/// The signature of a thinking block, built as its text streams.
#[derive(Default)]
pub struct ThinkingSignature {
    hasher: Sha256,
}

impl ThinkingSignature {
    /// The signature of a whole thinking text.
    pub fn of(thinking: &str) -> String {
        let mut signature = Self::default();
        signature.update(thinking);
        signature.finish()
    }

    /// Add the next part of the block's thinking text.
    pub fn update(&mut self, thinking: &str) {
        self.hasher.update(thinking.as_bytes());
    }

    /// The signature of the text added so far; starts the next block afresh.
    pub fn finish(&mut self) -> String {
        let digest = std::mem::take(&mut self.hasher).finalize();
        base64::engine::general_purpose::STANDARD.encode(digest)
    }
}

impl std::fmt::Debug for ThinkingSignature {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThinkingSignature").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signature_is_base64_sha256_of_the_text() {
        // printf 'abc' | sha256sum | xxd -r -p | base64
        assert_eq!(
            ThinkingSignature::of("abc"),
            "ungWv48Bz+pBQUDeXa4iI7ADYaOWF3qctBD/YfIAFa0="
        );
    }

    #[test]
    fn streamed_parts_sign_like_the_whole_text_and_reset() {
        let mut signature = ThinkingSignature::default();
        signature.update("Let me ");
        signature.update("think. 思考");
        assert_eq!(
            signature.finish(),
            ThinkingSignature::of("Let me think. 思考")
        );
        assert_eq!(signature.finish(), ThinkingSignature::of(""));
    }
}
