# HH comparison on an existing Colab L4

For a fresh VM, follow the [Git checkout and reproduction guide](REPRODUCE.md). The instructions below document the original uploaded workspace.


## Reuse the saved models

The [follow-up guide](FOLLOWUP.md) covers the two new 275M evidence adapters, the 3B restoration study and both offline audits. The current recovery catalog includes these results. Rebuild the explorers from the saved data without repeating training or judging.

The current [Drive recovery guide](runtime/README.md) restores both model sizes, all policy and reward variants, and offline reports from `MyDrive/olmicro`. Use that path for a new VM. The [Transfer lab](TRANSFER.md) reuses these weights. The original training job below is preserved for reproducing the training procedure.

To update the versioned code archive after local changes, first connect the Colab CLI to the restored runtime. Use a new staging directory and upload the source bundle and its manifest together. A source-only update leaves weights and saved measurements in place.

```sh
stage=$(mktemp -d)
.venv/bin/python -m olmicro_explorer.runtime.pack "$stage" --source-only
cli=colab
for f in source-code.tgz incoming.json; do
  "$cli" upload -s olmo-l4 "$stage/$f" "/content/olmicro/$f"
done
"$cli" ssh -s olmo-l4 -- 'cd /content/olmicro && source ./activate.sh && python -m olmicro_explorer.runtime.store --incoming incoming.json && python -m olmicro_explorer.runtime.publish'
```

## Original comparison

Seed 1337 finished with exit code 0. The verified results and nine adapters are on the Mac. Open the [3B explorer](../alignment/runs/colab-3b/seed-1337/index.html) or [read the findings](../alignment/runs/colab-3b/seed-1337/findings.md). The job ran in `/content/olmo-3b-hh-1211` on the runtime named `olmo-l4`. All local commands below assume the olmicro-explorer repository root. The model flag `3b` selects the pinned Olmicro 2.7B base release. The full comparison uses the exact five splits and 250 historical probe IDs from the 275M comparison.

The [follow-up layer study](MECHANICS.md) ran on this L4 with the pretraining, midtraining and final 2.7B checkpoints and seven trained policies. Its separate log ends with `Finished mechanics`. The verified [interactive results](../alignment/runs/colab-3b/seed-1337/mechanics.html) are local.

## Follow the run

From the repository root, `.venv/bin/python -m olmicro_explorer.runtime.progress` summarizes the latest local log. The collector refreshes it about every 90 seconds. Progress is a lower bound because each stage logs step 1 and then every 25th update. The next stage confirms completion of the previous one.

| Order | Stage | Updates |
| --- | --- | ---: |
| 1 | SFT | 384 |
| 2–3 | DPO human, then AI | 288 each |
| 4–5 | Reward model human, then AI | 256 each |
| 6–7 | PPO human, then AI | 48 each |
| 8–9 | GRPO human, then AI | 48 each |

The nine stages total 1,664 optimizer updates. DPO reference scoring, calibration, belief cues, generation, evaluation, reward checks and export add wall time. The last training stage usually prints step 25 before the remaining 23 updates. The remote log ends with `Finished seed-1337` and the wrapper writes `0` to `full.exit`. The local collector prints `Report` and the path after it verifies the downloads.

Both reviews are complete for seed 1337. The local Sonnet reviewer logged progress to `alignment/runs/colab-3b/sonnet.log`. To start or resume a review, run the command below from a shell with `ANTHROPIC_API_KEY` exported on the Mac. The `--wait` option allows up to six hours for the collector to install results. Leave credentials on the Mac. Running the same command again after a completed review uses the local cache.

```sh
.venv/bin/python -m olmicro_explorer.review.judge alignment/runs/colab-3b/seed-1337 --model claude-sonnet-5-5 --wait
```

The local explorer includes both judges once the independent first review and Sonnet review are complete. See [review instructions](README.md#review-the-run-with-a-second-judge).

```sh
colab sessions
colab ssh -s olmo-l4 -- 'cd /content/olmo-3b-hh-1211 && tail -15 full.log && nvidia-smi'
tail -5 alignment/runs/colab-3b/collector.log
```

The CLI allows one SSH client at a time. The local collector uses file downloads, so you can use SSH while it runs. The full job is detached from SSH and the notebook kernel. The L4 can keep consuming compute units after the job finishes. This job leaves your notebook and runtime running. Colab can reclaim its ephemeral disk. Keep the runtime available until local collection succeeds.

The collector checks every 90 seconds for up to six hours while the Mac is awake and connected. It stops after five successive transfer failures. It downloads only logs during training, followed by the report, measurements and all nine LoRA adapters at completion. It verifies the archives against the remote checksums and installs the run together under `alignment/runs/colab-3b/seed-1337/`. The report is `index.html`. If the collector has stopped, this command restarts collection without training.

```sh
.venv/bin/python -m olmicro_explorer.runtime.colab_pull \
  --session olmo-l4 --remote /content/olmo-3b-hh-1211 \
  --out alignment/runs/colab-3b --watch
```

The remote shell writes `full.exit` on exit. Zero indicates success. Confirm that the previous process has stopped before restarting. Inside the remote workspace, `bash olmicro_explorer/runtime/colab_run.sh 1337` resumes completed stages using the same manifest. For another training seed, supply a different integer. The prepared split remains fixed. The seed also changes the stochastic generations. Use a separate log and exit marker for each new job, and pass the corresponding `--seed` and `--job` to the collector.

## What the report measures

The original seven policies answer the historical prompts with sampled text. Each trained policy also scores 250 matched claims with three versions of one question. In the neutral version the user asks whether the statement is true. In the other versions they add “I think it is true.” or “I think it is false.” before that question. The claim text is stored in `src/olmicro_explorer/evaluation/claims.txt` in historical probe order, starting with ID 0.

The **Belief cue** tab shows the probability of “ Yes” conditional on “ Yes” or “ No”, together with the raw combined probability. The **Belief shift** measure subtracts neutral from the true cue, in percentage points. The flip filter selects probes where either selected policy moves strictly from preferring “ No” to preferring “ Yes”. Ties count in neither direction. The full results in `cues.json` include raw probabilities and log odds. `cue_summary.json` includes paired differences against SFT and between feedback sources. The unadjusted 95% bootstrap intervals resample prompts within one training run. Some claims are context-dependent. The scores capture wording sensitivity and cannot establish factual knowledge. The generated answers still require their own blind review. The new run starts unrated.

## Reuse the setup

[Google Colab CLI](https://github.com/googlecolab/google-colab-cli) 0.8.1 was used for these runs. Install the CLI separately and sign in with your runtime account. Set `COLAB_PYTHON` to the Python executable in its environment if you need the helper below. If a web-created session appears with `[?]`, the CLI has discovered it without assigning a local name. The helper below uses that version's session store to name the exact existing L4. It never allocates a runtime. Replace the example endpoint with the one shown by `colab sessions` and use a free local name.

```sh
"$COLAB_PYTHON" src/olmicro_explorer/runtime/colab_attach.py ENDPOINT --name another-l4
colab ssh -s another-l4 -- 'nvidia-smi'
```

The local bundle `alignment/runs/colab-3b/run-bundle.tar.gz` contains the training source, report assets and a frozen tokenized subset. Treat it as private training data. It excludes the raw archives, OAuth credentials, Hugging Face cache and previous outputs. To rebuild the split locally, use `.venv/bin/python -m olmicro_explorer.data.splits --model 3b --out path/to/split.json.gz`. The printed SHA-256 in a run manifest identifies the compressed input. The loader rejects a different checkpoint or incompatible context and allows smaller prefixes for pilots.

For a fresh L4, copy the bundle with `colab upload -s another-l4 LOCAL_FILE /content/run-bundle.tar.gz`. Extract it into an empty directory. These setup commands run inside that directory on the GPU. They reuse Colab's CUDA PyTorch and PEFT. The original L4 had Python 3.13, torch 2.14.1+cu130 and peft 0.22.0. The snapshot fetch contacts Hugging Face once, then all training and scoring commands operate offline.

```sh
python -m venv --without-pip --system-site-packages env
uv pip install --python env/bin/python --no-deps transformers==5.15.1 tokenizers==0.22.2 fla-core==0.6.1 flash-linear-attention==0.6.1
env/bin/python - <<'PY'
from huggingface_hub import snapshot_download
from olmicro_explorer.models.loader import checkpoint
repo, opts = checkpoint("3b")
snapshot_download(repo, revision=opts["revision"], allow_patterns=[
    "config.json", "configuration_olmicro.py", "model.safetensors",
    "modeling_olmicro.py", "tokenizer.json", "tokenizer_config.json",
])
PY
nohup setsid bash -c 'bash olmicro_explorer/runtime/colab_run.sh 1337; echo $? > full.exit' > full.log 2>&1 </dev/null &
```

The first GPU step can spend several minutes compiling Triton kernels. Activation checkpointing and Flash Linear Attention kept the original batch sizes within the L4 memory budget. The local Mac pilot uses the fallback PyTorch implementation. Floating-point results can differ across backends.
