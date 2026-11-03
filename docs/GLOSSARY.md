# Glossary

Each term has one meaning in this repository and in the paper.

## The data

| Term | Meaning |
|---|---|
| **call** | One vocalisation. One audio file holds one call. |
| **clip** | The audio file of one call. In the code, `clip` is the file name without its suffix. |
| **recording** | One continuous source recording. Calls are cut from a recording. A recording can hold calls of more than one bird. |
| **recording_id** | The identifier of a recording. The main split groups the calls on it. |
| **master table** | `data/<species>/metadata/<species>_master.csv`. It gives the bird, the recording and the call type of every call. |
| **subset** | A group of birds that is scored together. `aa` has `all`. `ag` has `lab` (12 birds recorded at one location) and `all` (all 16 birds). |
| **`aa`** | *Ara ambiguus*, the great green macaw. |
| **`ag`** | *Ara glaucogularis*, the blue-throated macaw. |

## The feature types

| Term | Meaning |
|---|---|
| **feature type** | One way of turning a call into a vector: the embedding of one of the 15 pre-trained models, or one of the 3 MFCC sets. In the code, a `model`. |
| **pre-trained model** | A model trained on other audio, used here without further training. |
| **frozen** | The weights of the model are not changed. |
| **embedding** | The output vector of a model for one call. AVES and BirdAVES give more than one vector (window) for a call that is longer than their input. |
| **MFCC** | Mel-frequency cepstral coefficients. |
| **CMVN** | Mean and variance normalisation of the MFCC within each recording. |

## The methods

| Term | Meaning |
|---|---|
| **linear probe** | A logistic regression classifier trained on the frozen embeddings. |
| **nearest-centroid classifier** | Assigns a call to the bird whose prototype is most similar by cosine similarity. |
| **prototype** | The mean embedding of the training calls of one bird. |
| **projection head** | One linear layer, trained on top of the frozen embeddings with a prototypical or a supervised contrastive (SupCon) loss. |
| **recording-grouped split** | Five folds that group the calls by `recording_id` (`GroupKFold`). No recording is in both the training and the test data. |
| **random split** | Five stratified folds that ignore the recording (`StratifiedKFold`). |
| **balanced accuracy** | The share of each bird's calls assigned to the right bird, averaged over the birds. Chance is 1 divided by the number of birds. |
| **pairwise matching** | Deciding whether two calls come from the same bird, from their cosine similarity. Scored with ROC-AUC and the equal error rate (EER). Pairs of calls from one recording are left out. |
| **AMI** | Adjusted mutual information between the k-means clusters and the birds. |
| **source recording** | The test that classifies each bird's calls by the recording they came from. The result files call it `domain_shift`. |
| **open set** | Calls of birds that were absent from training. |

## Plain words

Use the plain wording in a comment, a docstring or a documentation file.

| Instead of | Write |
|---|---|
| ablation | changing one thing while holding the rest the same |
| overfits | learns the training data instead of the general pattern |
| early stopping | stops when the score stops improving |
| logit | the raw score |
| backbone | the pre-trained model |
| hyperparameter | setting |
| fine-tune | continue training the model itself |
