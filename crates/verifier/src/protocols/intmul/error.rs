// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

use binius_iop::logup_star::Error as LogupError;
use binius_ip::{
	channel::Error as ChannelError, prodcheck::Error as ProdcheckError,
	sumcheck::Error as SumcheckError,
};

#[derive(thiserror::Error, Debug)]
pub enum Error {
	#[error("transcript error")]
	Transcript(#[from] binius_transcript::Error),
	#[error("channel error")]
	Channel(#[from] ChannelError),
	#[error("sumcheck verify error")]
	SumcheckVerify(#[from] SumcheckError),
	#[error("prodcheck verify error")]
	ProdcheckVerify(#[from] ProdcheckError),
	#[error("logup* verify error")]
	LogupVerify(#[from] LogupError),
}
