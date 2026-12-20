mod model;
mod neural;
mod patcher;
mod server;
mod transformer;

use clap::{Parser, Subcommand};
use model::{DecodeMode, GenerateRequest, ToyByteLm};
use neural::{NeuralGenerateRequest, TinyByteNeuralLm, train_default_checkpoint};
use std::net::SocketAddr;
use std::path::PathBuf;
use transformer::{TinyByteTransformer, train_transformer_checkpoint};

#[derive(Parser, Debug)]
#[command(name = "fast-blt-rs")]
#[command(about = "A minimal Rust Fast BLT-style byte generation prototype")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    Serve {
        #[arg(long, default_value = "127.0.0.1:8787")]
        addr: SocketAddr,
        #[arg(long, default_value = "checkpoints/tiny-byte-neural.json")]
        checkpoint: PathBuf,
    },
    TrainNeural {
        #[arg(long, default_value = "checkpoints/tiny-byte-neural.json")]
        checkpoint: PathBuf,
    },
    GenerateNeural {
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_bytes: usize,
        #[arg(long, default_value = "checkpoints/tiny-byte-neural.json")]
        checkpoint: PathBuf,
    },
    TrainTransformer {
        #[arg(long, default_value = "checkpoints/tiny-byte-transformer.json")]
        checkpoint: PathBuf,
    },
    GenerateTransformer {
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_bytes: usize,
        #[arg(long, default_value = "checkpoints/tiny-byte-transformer.json")]
        checkpoint: PathBuf,
    },
    Generate {
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value = "speculative")]
        mode: DecodeMode,
        #[arg(long, default_value_t = 128)]
        max_bytes: usize,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Serve { addr, checkpoint } => server::serve(addr, checkpoint).await,
        Command::TrainNeural { checkpoint } => {
            let summary = train_default_checkpoint(&checkpoint)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }
        Command::GenerateNeural {
            prompt,
            max_bytes,
            checkpoint,
        } => {
            let model = TinyByteNeuralLm::load(&checkpoint)?;
            let response = model.generate(NeuralGenerateRequest { prompt, max_bytes }, true);
            println!("{}", serde_json::to_string_pretty(&response)?);
            Ok(())
        }
        Command::TrainTransformer { checkpoint } => {
            let summary = train_transformer_checkpoint(&checkpoint)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }
        Command::GenerateTransformer {
            prompt,
            max_bytes,
            checkpoint,
        } => {
            let model = TinyByteTransformer::load(&checkpoint)?;
            println!("{}", model.generate(&prompt, max_bytes));
            Ok(())
        }
        Command::Generate {
            prompt,
            mode,
            max_bytes,
        } => {
            let model = ToyByteLm::default_trained();
            let response = model.generate(GenerateRequest {
                prompt,
                mode,
                max_bytes,
                draft_window: 6,
            });
            println!("{}", serde_json::to_string_pretty(&response)?);
            Ok(())
        }
    }
}
