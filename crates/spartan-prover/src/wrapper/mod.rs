// Copyright 2026-2027 The Binius Developers

//! Spartan wrapper prover for ZK-wrapped IOP proving.
//!
//! This crate provides [`ZKWrappedProverChannel`], the prover-side counterpart to
//! [`ZKWrappedVerifierChannel`]. It wraps a [`BaseFoldProverChannel`] and records all channel
//! operations. After the inner proof is run through the channel, [`finish`] replays the
//! interaction through a [`ReplayChannel`] to fill the outer witness, then runs the outer IOP
//! prover.
//!
//! [`ZKWrappedVerifierChannel`]: binius_spartan_verifier::wrapper::ZKWrappedVerifierChannel
//! [`BaseFoldProverChannel`]: binius_iop_prover::basefold::channel::BaseFoldProverChannel
//! [`finish`]: ZKWrappedProverChannel::finish

pub mod replay_channel;
mod zk_wrapped_prover_channel;

pub use replay_channel::ReplayChannel;
pub use zk_wrapped_prover_channel::ZKWrappedProverChannel;
