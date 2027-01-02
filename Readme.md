# SAGE: Scale-Aware Gradual Evolution for Continual Knowledge GraphEmbedding

---

[[project]](git@github.com:yayayacc/Dynamic-Embedding.git)

This repo is about our paper [SAGE: Scale-Aware Gradual Evolution for Continual Knowledge GraphEmbedding]()

NEWS

[2025.5.15] :fire::fire::fire: Our paper is accepted by KDD 2025!!!

[2025.2.11] :fire::fire::fire: Our paper is submitted to KDD 2025!!!

## How to use

```bash
conda create -n sage python=3.10 -y
conda activate sage
git clone https://anonymous.4open.science/r/SAGE
pip install -r requirements.txt 
python main.py
```

### Embedding dimensions

`-dim_strategy` selects how the embedding dimension of each snapshot is chosen:

- `manual` (default): use the values of `-emb_dim`, `-emb_dim2`, ..., `-emb_dim5`
- `formula`: calculate them from the size of the graph with the paper's log formula, `P = A * ln(N) + B`, where `N` is the number of training facts so far and `P = dimension * (entities + relations)`. The `-emb_dim*` values are then ignored.

```bash
python main.py -dataset ENTITY -dim_strategy formula
python src/dimensions.py data/ENTITY   # only show the dimensions, without training
```

The paper does not print `A` and `B`: they were read from its Figure 3. The formula covers about 27,900 to 185,900 training facts, so it stops with an error on `graph_higher`, whose first snapshot has only 6,000.

<!-- ## Citation -->

<!-- If you use this repo or found it useful, please cite us by:
```
TODO
``` -->

## License
SAGE's code are released under the MIT License.



### Other base models (extension)

The released code only supported TransE (`-embedding_model` had no effect). We added DistMult and ComplEx
(`src/model/kge_scores.py`, used by `src/model/BaseModel.py`); the rest of the pipeline is unchanged.

```bash
python main.py -dataset FACT -seed 55 -embedding_model DistMult -margin 1
python main.py -dataset FACT -seed 55 -embedding_model ComplEx -margin 1
python main.py -dataset FACT -seed 55 -embedding_model ComplEx -margin 1 -using_reconstruct_loss False
```

ComplEx needs even dimensions. Logs: `results/fact_DistMult_*.txt` and `results/fact_ComplEx_*.txt`.
`tools/analyze.py LOGDIR OUTDIR` builds the result tables and figures from the logs (one folder per setup).



### Other base models (extension)

The released code only supported TransE (`-embedding_model` had no effect). We added DistMult and ComplEx
(`src/model/kge_scores.py`, used by `src/model/BaseModel.py`); the rest of the pipeline is unchanged.

```bash
python main.py -dataset FACT -seed 55 -embedding_model DistMult -margin 1
python main.py -dataset FACT -seed 55 -embedding_model ComplEx -margin 1
python main.py -dataset FACT -seed 55 -embedding_model ComplEx -margin 1 -using_reconstruct_loss False
```

ComplEx needs even dimensions. Logs: `results/fact_DistMult_*.txt` and `results/fact_ComplEx_*.txt`.
