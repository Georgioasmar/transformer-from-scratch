# How much does attention help a small language model?

I compared a fixed-context feedforward model with a three-block causal Transformer on story text. The decoder uses a 48-token context and 192-dimensional embeddings.

| Original run | Validation perplexity |
|---|---:|
| Feedforward | 56.4 |
| Transformer | 21.2 |

Lower perplexity means the model assigned more probability to the observed next tokens. The architectures and context lengths differ, so the comparison cannot isolate the effect of attention alone.

## Explore the implementation

Start with the causal mask in [model.py](model.py). It prevents each position from seeing later words. Follow the attention head into the residual block and decoder. The [study](study.ipynb) trains the baseline, visualizes attention and trains the decoder for 2,500 steps. It saves weights locally.

Place the original course corpus at data/input.txt. GPU acceleration is optional. Results above come from the original notebook and may vary on rerun.

Adapted from LebNet coursework by Georgio El Asmar. The exercises use supplied training, data and baseline scaffolding.

## Run

From this directory in a Python virtual environment, run `python -m pip install -r requirements.txt` and `jupyter lab study.ipynb`. Execute cells in order. Supply the data locally.

## Interactive demo

After training, run `streamlit run playground.py`. Select a layer to inspect causal attention, adjust temperature and sample a continuation. Keep the exact training corpus alongside the weights because it determines token IDs.
