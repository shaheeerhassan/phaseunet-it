"""
EDetector demo: P/S seismic phase picking with a 1D U-Net.

Run:   python app.py            (then open http://127.0.0.1:7860)
       python app.py --share    (public link, e.g. from Google Colab)
"""
import argparse
import os
import time

import gradio as gr
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

from unet import UNet1D

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "best_model_v2.pth")
SAMPLES_DIR = os.path.join(HERE, "samples")
CATALOG_PATH = os.path.join(SAMPLES_DIR, "samples.csv")

FS = 100.0        # sampling rate (Hz)
WINDOW = 12000    # model window: 120 s at 100 Hz

# ----------------------------------------------------------------------------
# Load model and sample catalogue
# ----------------------------------------------------------------------------
if not os.path.exists(MODEL_PATH):
    raise SystemExit(f"Model file not found: {MODEL_PATH}\n"
                     "Copy best_model_v2.pth into this folder.")
if not os.path.exists(CATALOG_PATH):
    raise SystemExit(f"Sample catalogue not found: {CATALOG_PATH}\n"
                     "Unzip samples.zip so that samples/samples.csv exists.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet1D(num_classes=3).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.eval()

catalog = pd.read_csv(CATALOG_PATH)
catalog["label"] = catalog["label"].astype(str)
LABELS = catalog["label"].tolist()


# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------
def preprocess(wf_enz):
    """(3, N) in E,N,Z order -> Z,N,E, each component normalised."""
    wf = np.asarray(wf_enz, dtype=np.float32)[[2, 1, 0], :]
    mean = wf.mean(axis=1, keepdims=True)
    std = wf.std(axis=1, keepdims=True)
    return (wf - mean) / (std + 1e-8)


def predict_probs(wf_enz, stride=6000):
    """Class probabilities (3, N). Longer inputs use overlapping 120 s windows."""
    wf = np.asarray(wf_enz, dtype=np.float32)
    n = wf.shape[1]
    starts = list(range(0, max(n - WINDOW, 0) + 1, stride))
    if starts[-1] + WINDOW < n:
        starts.append(n - WINDOW)

    probs = np.zeros((3, n), dtype=np.float64)
    counts = np.zeros(n)
    for s0 in starts:
        seg = preprocess(wf[:, s0:s0 + WINDOW])
        length = seg.shape[1]
        if length < WINDOW:
            seg = np.pad(seg, ((0, 0), (0, WINDOW - length)))
        x = torch.from_numpy(seg).unsqueeze(0).to(device)
        with torch.no_grad():
            p = torch.softmax(model(x).float(), dim=1)[0].cpu().numpy()
        probs[:, s0:s0 + length] += p[:, :length]
        counts[s0:s0 + length] += 1
    return probs / np.maximum(counts, 1)


def pick(probs, idx, threshold):
    i = int(probs[idx].argmax())
    conf = float(probs[idx][i])
    return i, conf, conf >= threshold


# ----------------------------------------------------------------------------
# Loading the waveform to analyse
# ----------------------------------------------------------------------------
def load_uploaded(path):
    wf = np.load(path)
    if wf.ndim != 2:
        raise gr.Error(f"Expected a 2-D array, got shape {wf.shape}.")
    if wf.shape[0] != 3 and wf.shape[1] == 3:
        wf = wf.T
    if wf.shape[0] != 3:
        raise gr.Error(f"Expected shape (3, N) in E,N,Z order, got {wf.shape}.")
    if wf.shape[1] < 1000:
        raise gr.Error("Waveform is too short (need at least 10 s at 100 Hz).")
    return wf.astype(np.float32)


def load_sample(label):
    row = catalog[catalog["label"] == label].iloc[0]
    wf = np.load(os.path.join(SAMPLES_DIR, row["file"]))
    true_p = None if pd.isna(row["true_p"]) else int(row["true_p"])
    true_s = None if pd.isna(row["true_s"]) else int(row["true_s"])
    return wf, true_p, true_s, row


# ----------------------------------------------------------------------------
# Plot, table and summary
# ----------------------------------------------------------------------------
def make_figure(wf, probs, picks, true_p, true_s, threshold, title):
    t = np.arange(wf.shape[1]) / FS
    fig = Figure(figsize=(12, 7.5), dpi=100)
    ax = fig.subplots(4, 1, sharex=True,
                      gridspec_kw={"height_ratios": [1, 1, 1, 1.4]})

    for a, name, ch in zip(ax[:3], ["E", "N", "Z"], [0, 1, 2]):
        a.plot(t, wf[ch], lw=0.5, color="0.15")
        a.set_ylabel(f"{name} (counts)", fontsize=9)
        a.grid(alpha=0.25)

    ax[3].plot(t, probs[1], color="tab:blue", lw=1.3, label="P probability")
    ax[3].plot(t, probs[2], color="tab:red", lw=1.3, label="S probability")
    ax[3].axhline(threshold, color="0.5", ls="-.", lw=0.8)
    ax[3].set_ylim(0, 1.05)
    ax[3].set_ylabel("Probability", fontsize=9)
    ax[3].set_xlabel("Time (s)")
    ax[3].grid(alpha=0.25)

    for phase, color in [("P", "tab:blue"), ("S", "tab:red")]:
        i, conf, det = picks[phase]
        if det:
            for a in ax:
                a.axvline(i / FS, color=color, ls="--", lw=1.2)
    for val in (true_p, true_s):
        if val is not None:
            for a in ax:
                a.axvline(val / FS, color="green", ls=":", lw=1.8)

    # legend entries for the vertical lines
    ax[3].plot([], [], color="0.3", ls="--", label="model pick")
    ax[3].plot([], [], color="green", ls=":", label="catalogue (analyst) pick")
    ax[3].legend(loc="upper right", fontsize=8, ncol=2)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def make_table(picks, true_p, true_s):
    rows = []
    for phase, truth in [("P", true_p), ("S", true_s)]:
        i, conf, det = picks[phase]
        row = {
            "Phase": phase,
            "Model pick (s)": round(i / FS, 2) if det else "no detection",
            "Confidence": round(conf, 3),
            "Catalogue (s)": round(truth / FS, 2) if truth is not None else "-",
            "Error (s)": "-",
        }
        if det and truth is not None:
            row["Error (s)"] = round((i - truth) / FS, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def make_summary(picks, true_p, true_s, kind, elapsed):
    det_p, det_s = picks["P"][2], picks["S"][2]
    lines = []
    if kind == "noise":
        if det_p or det_s:
            lines.append("**Result: false alarm.** This is a noise-only recording, "
                         "but the model reported a pick above the threshold.")
        else:
            lines.append("**Result: correctly classified as noise.** "
                         "No P or S pick above the threshold.")
    elif det_p or det_s:
        lines.append("**Result: earthquake detected.**")
    else:
        lines.append("**Result: no detection** above the threshold "
                     "(try lowering it).")

    for phase, truth in [("P", true_p), ("S", true_s)]:
        i, conf, det = picks[phase]
        if det and truth is not None:
            err = (i - truth) / FS
            verdict = "good" if abs(err) <= 0.5 else "**large error**"
            lines.append(f"- {phase}: picked at {i / FS:.2f} s, "
                         f"{err:+.2f} s from the catalogue ({verdict}).")
        elif det:
            lines.append(f"- {phase}: picked at {i / FS:.2f} s "
                         f"(confidence {conf:.2f}).")
    lines.append(f"\nInference time: {elapsed * 1000:.0f} ms on {device.type.upper()}.")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Gradio callback
# ----------------------------------------------------------------------------
def run(choice, uploaded, threshold):
    if uploaded is not None:
        path = getattr(uploaded, "name", uploaded)
        wf = load_uploaded(path)
        true_p = true_s = None
        kind = "upload"
        title = f"Uploaded file: {os.path.basename(path)}"
    else:
        wf, true_p, true_s, row = load_sample(choice)
        kind = row["kind"]
        title = row["label"]

    t0 = time.time()
    probs = predict_probs(wf)
    elapsed = time.time() - t0

    picks = {"P": pick(probs, 1, threshold), "S": pick(probs, 2, threshold)}
    fig = make_figure(wf, probs, picks, true_p, true_s, threshold, title)
    return fig, make_table(picks, true_p, true_s), \
        make_summary(picks, true_p, true_s, kind, elapsed)


# ----------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------
INTRO = """
# EDetector: P and S wave picking with a 1D U-Net

Trained on the **INSTANCE** dataset (Italy, 2005-2020, 100 Hz).
**Input:** a 3-component seismogram (E, N, Z), 120 s, raw counts.
**Output:** probability curves for P and S arrivals and the picked arrival times.

Choose a prerecorded waveform and press **Run model**.
Dashed lines are the model's picks; green dotted lines are the analyst picks from the catalogue.
"""

LIMITS = """
**Limits:** trained only on Italian data; one P and one S pick per window;
weak events (magnitude below about 1.5) are often missed; a few noise-only
recordings still produce false picks.
"""

with gr.Blocks(title="EDetector") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            sample = gr.Dropdown(choices=LABELS, value=LABELS[0],
                                 label="Prerecorded waveform")
            upload = gr.File(label="Or upload your own (.npy, shape (3, N), E/N/Z, 100 Hz)",
                             file_types=[".npy"])
            thr = gr.Slider(0.1, 0.95, value=0.5, step=0.05,
                            label="Detection threshold")
            btn = gr.Button("Run model", variant="primary")
            summary = gr.Markdown()
            gr.Markdown(LIMITS)
        with gr.Column(scale=3):
            plot = gr.Plot(label="Waveform and model output")
            table = gr.Dataframe(label="Picks", interactive=False)

    outputs = [plot, table, summary]
    btn.click(run, [sample, upload, thr], outputs)
    sample.change(run, [sample, upload, thr], outputs)
    thr.release(run, [sample, upload, thr], outputs)
    demo.load(run, [sample, upload, thr], outputs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true",
                        help="create a public gradio.live link (use on Colab)")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    demo.launch(share=args.share, server_port=args.port)
