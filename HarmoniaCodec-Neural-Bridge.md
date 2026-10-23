HarmoniaCodec Neural Bridge — Wiki

Revision status (as stated by the files): "written by reading; NOT executed." The environment these edits were written in had no torch, transformers, whisper or network. Syntax, undefined names and shape arithmetic were checked; test_harmonia_neural_fixes.py (16 tests, no downloads) was written but not run.

---

Overview

The revision adds a semantic conditioning path to harmonia_neural.py — a frozen speech-model feature extractor feeding the diffusion head that operates over codec latents. The headline change is the Whisper backend; the remaining changes bring the training loop and feature plumbing into a state where any semantic backend can run.

Base file: harmonia_neural__3_.py (1284 lines), the newest of the four uploaded copies. train.py (uploaded earlier) belongs to a different project and is not part of this revision.

---

Architecture

```
audio (24 kHz)
   │
   ├─→ SemanticAnchor (frozen backbone)
   │        whisper  → ~50 fps, d_model
   │        wavlm    → ~50 fps, hidden_size
   │        mfcc     → 100 fps, proj_dim
   │        │
   │        └─→ projector: Linear(feat_dim, proj_dim) → (B, T_sem, proj_dim)
   │
   ├─→ AcousticEncoderNN (strides 2·4·5·5 = 200×)
   │        → latents (B, T_lat, latent_dim), T_lat ≈ sr/200
   │
   └─→ DiffusionHeadNN
            _align_time(sem, T_lat)          ← the bridge join
            CondVelocityNet(zt, t, sem)
            CFG dropout on sem at training
            ↓
         latents → from_cb → SubBandDecoderNN → waveform
```

The join is _align_time. Semantic features arrive at 50–100 fps; latents run at sr/200 (120 fps at 24 kHz). The two rates must match along the time axis before lat_in(z) + sem_proj(sem) can be evaluated.

---

Components

SemanticAnchor

Frozen feature extractor plus a trainable projector.

Attribute Meaning
backend_requested the backend asked for at construction
backend_active the backend that actually loaded
using_fallback True when active is mfcc and requested was not
fallback_reason per-backend failure text, joined
degraded_resample True when torchaudio is absent (linear-interp path)
whisper_layer -1 = post-LN; 0..n_blocks = after that many blocks
whisper_enc the frozen encoder instance, or None

Backend resolution order:

backend Order tried
"whisper" whisper → mfcc
"wavlm" wavlm → mfcc
"mfcc" mfcc
"auto" whisper → wavlm → mfcc

whisper_encoder= accepts an already-built encoder, so a locally converted checkpoint or a test stub can be injected without a download.

Whisper integration

The stock openai-whisper encoder forward asserts a fixed 30 s input (3000 mel frames). The revision runs the encoder stages directly:

```python
h = F.gelu(enc.conv1(log))
h = F.gelu(enc.conv2(h))
h = h.permute(0, 2, 1)                    # (B, T_enc, d)
h = (h + enc.positional_embedding[:h.shape[1]]).to(h.dtype)
for blk in list(enc.blocks)[:stop]:
    h = blk(h)
if k == -1:
    h = enc.ln_post(h)
```

The log-mel front end follows the openai-whisper recipe: n_fft=400, hop=160, Hann window, clamp 1e-10, log10, floor at max − 8, then (x + 4) / 4. The filterbank comes from whisper.audio.mel_filters.

Segments longer than the encoder context raise rather than silently truncating.

_align_time(x, T)

Linear resample of a (B, T', D) sequence to exactly T frames. No-op when T' == T. Applied in both DiffusionHeadNN.loss and DiffusionHeadNN.sample.

_to_16k(x, sr)

(B, T) at sr → (B, T16) at 16 kHz. Uses torchaudio.functional.resample when available, otherwise linear interpolation with the target length rounded from the ratio. Returns the input unchanged when sr == 16000.

---

Configuration

ModelCfg additions

Field Default Meaning
semantic_backend "whisper" whisper / wavlm / mfcc / auto
whisper_model "base" openai-whisper model name (tiny/base/small/medium/…)
whisper_layer -1 -1 = final post-LN; 0..n_blocks

Because the default backend changed from WavLM to Whisper, checkpoints trained under the previous default will not load. No checkpoints ship with the tree.

TrainCfg addition

Field Default Meaning
allow_semantic_fallback False permit MFCC when the requested backend is missing

CLI flags (added to train)

```
--semantic-backend {whisper,wavlm,mfcc,auto}   default: whisper
--whisper-model NAME                           default: base
--no-semantic                                  disable SemanticAnchor
--allow-semantic-fallback                      permit MFCC fallback
```

---

Training-loop changes

_d_step

The discriminator update is factored into its own function. The generator forward runs under torch.no_grad(); the discriminator loss is built with grad enabled, then backpropagated, gradient-clipped and stepped.

```python
with torch.no_grad():
    y_det = model(x)["y"]
xw = x.unsqueeze(1)
T = min(xw.shape[-1], y_det.shape[-1])
d_loss = hinge_d(msd(xw[..., :T]), msd(y_det[..., :T])) + \
         hinge_d(mpd(xw[..., :T]), mpd(y_det[..., :T]))
```

Semantic guards

Two checks surround model construction:

· semantic_preflight — runs before any object is built. Raises if the requested backend cannot be imported and allow_semantic_fallback is False.
· semantic_postcheck — runs after the model is built. Raises if the backend package imported but weights failed to load (offline, bad name) and fallback is not allowed.

Both produce messages that name the backend, the reason, and the three ways to proceed (semantic_backend='mfcc', use_semantic=False, or allow_semantic_fallback=True).

Checkpoint compatibility

load_ckpt now includes use_semantic, semantic_backend and whisper_model in its cfg comparison, alongside the pre-existing architecture keys. A backend change produces a named mismatch error rather than a state_dict error.

---

Other changes in the revision

Area Change
harp_loss_stft accepts (B, T) or (B, 1, T); squeezes the channel axis, uses a Hann window, passes the real bin count to band_weight
SemanticAnchor.train() re-forces frozen backbones to eval after super().train(mode)
_to_16k always resamples to 16 kHz instead of passing audio through at the wrong rate
Whisper import requires load_model and audio.mel_filters; the PyPI package named plain whisper is a different project and is rejected by that check

Not touched: CausalTransposedConv1d (documented as known broken), VRVQ architecture, numpy codec.

---

Tests

test_harmonia_neural_fixes.py — 16 tests, no downloads.

Fixture / helper Role
StubWhisperEncoder reproduces the encoder attribute surface (conv1, conv2, positional_embedding, blocks, ln_post), tiny and randomly initialised
fake_mel monkeypatches SemanticAnchor._mel_filters to a constant filterbank

Area Coverage
Whisper shapes (2, 24000) → (2, 50, 48); backbone stays frozen
Layer selection -1, 0, 1, 3 produce distinct outputs; out-of-range raises
Context limit audio longer than the stub context raises
Fallback reporting missing encoder attribute and missing package both land in fallback_reason
Eval preservation frozen backbone stays in eval after train()
_to_16k identity at 16 kHz; correct length at 24 kHz without torchaudio
_align_time no-op when equal; correct target length otherwise
Diffusion head accepts semantic frames at a different rate for both loss and sample
harp_loss_stft real call-site shape; bin count reaches band_weight; multi-channel raises; empty list returns 0
Discriminator no_grad loss cannot backward; _d_step builds a graph and updates parameters
Train guards silent fallback refused; all preflight cases; postcheck with and without override
Config old config JSON without the new fields loads with defaults

The test file notes that each case should also be run against the v3 original by changing the import line, so the direction (fails old, passes new) is confirmed.

---

Dependencies and offline operation

Package Required for
torch core
torchaudio mel loss, high-quality resampling (falls back gracefully)
transformers WavLM backend
openai-whisper Whisper backend
numpy, scipy, soundfile data pipeline
pytest tests

whisper.load_model downloads weights on first use, cached under ~/.cache/whisper per that package. Injecting whisper_encoder= avoids the download. Fully offline training is available via --no-semantic or --semantic-backend mfcc.

---

File inventory

File Role
harmonia_neural_v3_to_fixed.diff the revision as a unified diff against harmonia_neural__3_.py
harmonia_neural.py the full patched module
HARMONIA_NEURAL_FIXES.md change table, Whisper details, run instructions
test_harmonia_neural_fixes.py 16 tests with stub encoder and filterbank

---

Running the tests

```bash
pip install torch torchaudio numpy scipy soundfile pytest
pytest -q test_harmonia_neural_fixes.py
```