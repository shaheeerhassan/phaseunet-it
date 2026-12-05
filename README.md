# EDetector demo

Web demo for the P/S phase picker (1D U-Net trained on INSTANCE, Italy).

## Folder layout

    edetector_demo/
      app.py
      unet.py
      requirements.txt
      best_model_v2.pth        <- your trained weights (from Google Drive)
      samples/                 <- unzip samples.zip here
        samples.csv
        s01.npy ...

## Run on your laptop (Python 3.10 - 3.12 recommended)

    python -m venv venv
    venv\Scripts\activate          (Windows)   |   source venv/bin/activate   (Mac/Linux)
    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:7860 in your browser. A GPU is not needed.

## Run on Google Colab

    %cd /content/drive/MyDrive/edetector_demo
    !pip install -q gradio
    !python app.py --share

Open the gradio.live link it prints.

## Input / output

Input : 3-component waveform, shape (3, N), order E, N, Z, 100 Hz, raw counts
        (N = 12000 for one 120 s window; longer files use sliding windows).
Output: P and S probability curves, picked arrival times and confidences.
