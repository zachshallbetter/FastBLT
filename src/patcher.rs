use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BytePatch {
    pub start: usize,
    pub end: usize,
    pub len: usize,
    pub text: String,
}

pub fn patch_bytes(bytes: &[u8], max_patch_len: usize) -> Vec<BytePatch> {
    assert!(max_patch_len > 0, "max_patch_len must be positive");
    let mut patches = Vec::new();
    let mut start = 0usize;

    for (idx, byte) in bytes.iter().enumerate() {
        let at_limit = idx + 1 - start >= max_patch_len;
        let boundary = matches!(
            byte,
            b' ' | b'\n' | b'\t' | b'.' | b',' | b';' | b':' | b'!' | b'?'
        );
        if at_limit || boundary {
            push_patch(bytes, start, idx + 1, &mut patches);
            start = idx + 1;
        }
    }

    if start < bytes.len() {
        push_patch(bytes, start, bytes.len(), &mut patches);
    }

    patches
}

fn push_patch(bytes: &[u8], start: usize, end: usize, patches: &mut Vec<BytePatch>) {
    if start == end {
        return;
    }
    patches.push(BytePatch {
        start,
        end,
        len: end - start,
        text: String::from_utf8_lossy(&bytes[start..end]).to_string(),
    });
}

#[cfg(test)]
mod tests {
    use super::patch_bytes;

    #[test]
    fn patches_are_deterministic() {
        let input = b"The byte latent transformer works.";
        let left = patch_bytes(input, 8);
        let right = patch_bytes(input, 8);
        assert_eq!(left, right);
        assert_eq!(left[0].text, "The ");
    }
}
