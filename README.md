# learn

Models for [Telvax](https://github.com/telvax/telvax), written in Telvax on `std.sparse` and `std.ml`. Each one gives the
results of scikit-learn for the same data: the tests run both and compare them.

```sh
tvpm add learn
```

```telvax
from learn.text import fit_tfidf, transform
from learn.bayes import fit_complement, predict

fn classify(train: List[Text], labels: List[Text], new: List[Text]) -> List[Text]:
    let v = fit_tfidf(train, 3000)
    let model = fit_complement(transform(v, train), labels, 1.0)
    predict(model, transform(v, new))
```

Every model is a plain value (a struct of lists and numbers), so `std.model.save(model, path)` writes it, together with
the vectorizer or the `std.ml.Features` it needs.

| Module | What it has | As scikit-learn's |
|---|---|---|
| `learn.text` | `tokenize`, `fit_counts(texts, max_features)`, `fit_tfidf(texts, max_features)`, `transform(v, texts) -> Sparse`; `options()` and `fit_counts_with` / `fit_tfidf_with(texts, Options(...))` for `max_df`, `min_df`, n-grams, stop words (`learn.stop_words.english_stop_words()`) and sublinear tf | `CountVectorizer`, `TfidfVectorizer` |
| `learn.bayes` | `fit_multinomial(x, y, alpha)`, `fit_complement(x, y, alpha)`, `predict`, `scores` | `MultinomialNB`, `ComplementNB` |
| `learn.linear` | `fit_linear(rows, y)`, `predict_linear`; `fit_logistic(x, y, c, iterations)`, `predict_logistic`, `probabilities`; `sparse_rows(rows)` | `LinearRegression`; `LogisticRegression(C=c)` (multinomial, L-BFGS) |
| `learn.svm` | `fit_svc(x, y, c, iterations)`, `predict_svc`, `decision` | `LinearSVC(C=c)` (squared hinge, one against the rest) |
| `learn.kernel_svm` | `fit_kernel_svc(rows, y, options)`, `predict_kernel_svc`, `pair_decisions`; `svc_options()` gives the defaults (`kernel` "rbf", "linear" or "poly", `c`, `gamma` with `None` for "scale", `degree`, `coef0`, `tol`) | `SVC` (libsvm: SMO, one-vs-one, a vote) |
| `learn.neighbors` | `fit_knn_classifier(rows, y, k)`, `predict_knn_classes`; `fit_knn_regressor(rows, y, k)`, `predict_knn_values` | `KNeighborsClassifier`, `KNeighborsRegressor` (Euclidean, uniform weights, brute force) |
| `learn.lda` | `fit_lda(counts, topics, max_iter, seed)`, `top_words`, `topic_shares` | `LatentDirichletAllocation` (batch variational Bayes) |
| `learn.tree` | `fit_forest_classifier(rows, y, trees, seed)`, `fit_forest_regressor(rows, y, trees, seed)`, `predict_classes`, `predict_values` | `RandomForestClassifier`, `RandomForestRegressor` (CART, bootstrap, `sqrt` features for classes, all for numbers) |

Labels are `Text`; dense features are `List[List[Float]]`; text features are a `Sparse` matrix.

## How close to scikit-learn

`tests/sklearn` runs the same steps in Telvax (`tvpm run main`) and in scikit-learn 1.5.2 (`reference.py`), on a corpus of
three topics, iris and diabetes (`tests/data`, written by `make_data.py`). Then `compare.py` checks them:

* **The same, digit for digit:**
  * the vocabulary and its 20 most frequent words, the counts and the idf;
  * the predictions and accuracy of both Naive Bayes, on counts and on TF-IDF;
  * the intercept, the ten coefficients and R² of least squares;
  * SVC with the three kernels on iris: the predictions, the support vectors of each class, the intercepts and the
    one-vs-one decisions. The solver follows libsvm step by step, down to keeping the kernel rows in `f32` and computing
    gamma "scale" with NumPy's pairwise sum, so it takes the same steps and stops at the same point;
  * the predictions of KNN on iris and its values on diabetes, ties included.
* **The same to three decimals:**
  * the accuracy and the log loss of logistic regression, on text and on iris;
  * the accuracy and the decision values of LinearSVC on the TF-IDF of tweet-sentiment-analysis (bigrams, `max_df`,
    sublinear tf).

  Both use another solver for the same objective: the L-BFGS of `learn.optimize`.
* **Vocabulary ties:** when terms tie at the `max_features` cut, scikit-learn keeps whichever its unstable sort puts first;
  `learn` keeps the first in alphabetical order. The test uses a cut without a tie.
* **LDA:** its start is drawn with the generator of Telvax, so its topics are not scikit-learn's. On the three-topic corpus
  both find the three topics, each with five words from one topic.
* **Close:** random forests use the generator of Telvax, so their trees are not scikit-learn's. Iris accuracy is 0.960 for
  both; diabetes R² is 0.402 against 0.430.

The TF-IDF values are stored as `f32` in `Sparse`, so their sums agree to about seven digits.

## Speed

The loops over the rows of the heavy models run natively, through five functions of `std.ml`: the objectives of logistic
regression and of LinearSVC, the E-step of LDA, the direction of L-BFGS, and the growing of the trees of a forest
(`grow_forest`, on every core). Everything else is Telvax. On 4,000 tweets
with 3,000 TF-IDF bigram features: logistic regression 2.2 s, LinearSVC 3.0 s, LDA 1.5 s; the whole tweet pipeline on
5,000 tweets takes 12 s, against 19 s for its Python version.

A forest grows its trees at the same time on every core. The seed of each tree is drawn from the forest's seed first, so
the forest is the same on any number of cores; `forest_reference` grows the same forest in Telvax, step by step, and the
tests require the two to be equal.

`learn` needs a Telvax with those functions (the release after 0.48.2).

Licensed under MIT or Apache-2.0, at your choice.
