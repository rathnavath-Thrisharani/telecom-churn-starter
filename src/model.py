from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

def train_lightgbm(X, y):
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    lgb_train = lgb.Dataset(X_train, label=y_train)
    lgb_val = lgb.Dataset(X_val, label=y_val, reference=lgb_train)
    params = {'objective':'binary','metric':'auc','verbosity':-1}
    model = lgb.train(params, lgb_train, valid_sets=[lgb_val], early_stopping_rounds=50, num_boost_round=500)
    preds = model.predict(X_val)
    print('AUC:', roc_auc_score(y_val, preds))
    return model
