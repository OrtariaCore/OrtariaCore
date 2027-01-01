//! SHA-256 whose state can be put aside, in the same form as the application in Go wrote it: a download begun by one goes on in the other.
use sha2::block_api::compress256;

#[derive(Clone)]
pub struct Sha {
    h: [u32; 8],
    buf: [u8; 64],
    len: u64,
}

impl Default for Sha {
    fn default() -> Sha {
        Sha { h: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19], buf: [0; 64], len: 0 }
    }
}

const MARK: &[u8; 4] = b"sha\x03";

impl Sha {
    pub fn add(&mut self, mut b: &[u8]) {
        let at = (self.len % 64) as usize;
        self.len += b.len() as u64;
        if at > 0 {
            let n = b.len().min(64 - at);
            self.buf[at..at + n].copy_from_slice(&b[..n]);
            b = &b[n..];
            if at + n < 64 {
                return;
            }
            compress256(&mut self.h, &[self.buf]);
        }
        let (blocks, rest) = b.as_chunks::<64>();
        compress256(&mut self.h, blocks);
        self.buf[..rest.len()].copy_from_slice(rest);
    }

    pub fn end(mut self) -> [u8; 32] {
        let (bits, at) = (self.len * 8, (self.len % 64) as usize);
        let mut pad = vec![0u8; if at < 56 { 56 - at } else { 120 - at }];
        pad[0] = 0x80;
        pad.extend(bits.to_be_bytes());
        self.add(&pad);
        let mut o = [0; 32];
        for (o, h) in o.as_chunks_mut::<4>().0.iter_mut().zip(self.h) {
            o.copy_from_slice(&h.to_be_bytes());
        }
        o
    }

    pub fn state(&self) -> Vec<u8> {
        let mut o = MARK.to_vec();
        o.extend(self.h.iter().flat_map(|h| h.to_be_bytes()));
        let at = (self.len % 64) as usize;
        o.extend(&self.buf[..at]);
        o.resize(100, 0);
        o.extend(self.len.to_be_bytes());
        o
    }

    pub fn from_state(b: &[u8]) -> Option<Sha> {
        let mut s = Sha { len: u64::from_be_bytes(b.get(100..108)?.try_into().ok()?), ..Sha::default() };
        if b.len() != 108 || &b[..4] != MARK {
            return None;
        }
        for (h, x) in s.h.iter_mut().zip(b[4..36].chunks_exact(4)) {
            *h = u32::from_be_bytes(x.try_into().ok()?);
        }
        s.buf.copy_from_slice(&b[36..100]);
        Some(s)
    }
}

pub fn sum(b: &[u8]) -> [u8; 32] {
    let mut s = Sha::default();
    s.add(b);
    s.end()
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_sums_whatever_the_pieces() {
        assert_eq!(hex(&sum(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(&sum(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        let b: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
        for step in [1, 55, 56, 63, 64, 65, 200] {
            let mut s = Sha::default();
            for p in b.chunks(step) {
                s.add(p);
                s = Sha::from_state(&s.state()).unwrap();
            }
            assert_eq!(s.end(), sum(&b), "{step}");
        }
        assert!(Sha::from_state(b"sha").is_none());
    }
}
