use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AirError {
    Metallib(String),
    Bitstream(String),
    Bitcode(String),
    Lower(String),
    Validate(String),
    Backend(String),
}

impl fmt::Display for AirError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Metallib(s) => write!(f, "metallib parse error: {s}"),
            Self::Bitstream(s) => write!(f, "bitstream error: {s}"),
            Self::Bitcode(s) => write!(f, "bitcode decode error: {s}"),
            Self::Lower(s) => write!(f, "air2naga lowering error: {s}"),
            Self::Validate(s) => write!(f, "naga validation error: {s}"),
            Self::Backend(s) => write!(f, "shader backend error: {s}"),
        }
    }
}

impl std::error::Error for AirError {}
