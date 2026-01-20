from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split

import models.dtr as dtr
import models.lr as lr
import models.mlp as mlp
import transformations.selection as selection

communities_and_crime = fetch_ucirepo(id=183)

x = communities_and_crime.data.features
y = communities_and_crime.data.targets

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=50, shuffle=True)

x_train_imp, x_test_imp, y_train_clean, y_test_clean = selection.clean_and_impute(
    x_train, x_test, y_train, y_test)

feats_f_regression = selection.selection(x_train_imp, y_train_clean, k=15)
selection.plot(feats_f_regression, "f_regression")
feats_gini = selection.selection_gini(x_train_imp, y_train_clean, k=15)
selection.plot(feats_gini, "gini")

selected_features_f_regression = [name for name, score in feats_f_regression]
selected_features_gini = [name for name, score in feats_gini]

x_train_sel_f_regression = x_train_imp.loc[:, selected_features_f_regression]
x_test_sel_f_regression = x_test_imp.loc[:, selected_features_f_regression]
x_train_sel_gini = x_train_imp.loc[:, selected_features_gini]
x_test_sel_gini = x_test_imp.loc[:, selected_features_gini]

x_train_scaled, x_test_scaled = mlp.scale(x_train_sel_gini, x_test_sel_gini)

mlp.mlp(x_train_scaled, y_train_clean, x_test_scaled, y_test_clean)
dtr.tree_regressor(x_train_sel_gini, y_train_clean, x_test_sel_gini, y_test_clean)
lr.linear_regression(x_train_sel_f_regression, y_train_clean, x_test_sel_f_regression, y_test_clean)
