import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris

iris_data = load_iris()

print(iris_data.keys())

iris = pd.DataFrame(iris_data.data, columns = iris_data.feature_names)
print(iris.head())

iris["MEDV"] = iris_data.target

sns.set(rc = {"figure.figsize" : (11.7, 8.27,)})
sns.displot(iris["MEDV"], bins = 30)
plt.show()

#prepare data train-test

x=iris[["petal length (cm)", "petal width (cm)"]]
y=iris["MEDV"]

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2, random_state=5)
#multivariable regression

from sklearn.linear_model import LinearRegression
lin_model = LinearRegression
lin_model.fit(x_train,y_train)

from sklearn.metrics import mean_squared_error
y_test_predict = lin_model.predict(x_test)

rmse_lin_model = (np.aqrt(mean_squared_error(y_test,y_test_predict)))
print("The RMSE in case of multivariable regression is ", rmse_lin_model)

#Polynomial Regression]
#formula = y=ax^2+bx+c same as y= m1x1 + m2x2 + x where x1= x^2

from sklearn.preprocessing import PolynomialFeatures
poly_feature = PolynomialFeatures(degree=2)

x_train_poly = poly_feature.fit_transform(x_train)

poly_model = LinearRegression()
poly_model.fit(x_train_poly, y_train)

x_test_poly = poly_feature.fit_transform(x_test)
y_test_predict_poly = poly_model.predict(x_test_poly)

rmse_poly_model = (np.sqrt(mean_squared_error(y_test_predict_poly)))
print("The RMSE in case of Polynomial Regression is ", rmse_poly_model)
