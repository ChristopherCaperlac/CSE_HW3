import cornac
from cornac.data import Reader
from cornac.eval_methods import CrossValidation
from cornac.models import PMF, UserKNN, ItemKNN

data = Reader().read('ratings_small.csv', sep=',', skip_lines=1)

models = [
    # PMF(k=10, max_iter=100, learning_rate=0.001, lambda_reg=0.001, seed=1),
    UserKNN(k=20, similarity="cosine"),
    UserKNN(k=30, similarity="cosine"),
    ItemKNN(k=20, similarity="cosine"),
    ItemKNN(k=30, similarity="cosine"),
]

cv = CrossValidation(data, n_folds=5, seed=1)
cornac.Experiment(eval_method=cv, models=models, metrics=[cornac.metrics.MAE(), cornac.metrics.RMSE()]).run()