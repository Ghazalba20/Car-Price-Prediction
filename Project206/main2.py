
# region Import Libraries
import numpy as np
import pandas as pd
import seaborn as sn
import matplotlib.pyplot as plt
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler,OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# endregion
path=r'C:\Users\Lenovo\PycharmProjects\Project206\Dataset\bama2.csv'
df=pd.read_csv(path)

#Primary data understanding
# def data_understanding(df):
#     print(df.head())
#     print(df.info())
#     print(df.describe())
#     # boxplot=sns.boxplot(df['Price'])
#     print(df.isnull().sum())
#     print(df.duplicated().sum())
#     print(df.dtypes)
#endregion

#Data cleaning
df = df.drop_duplicates()

df['price'] = (
    df['price']
    .astype('string')
    .str.replace(',', '', regex=False)
)

df['price'] = pd.to_numeric(df['price'], errors='coerce')

#  تمیز کردن Karkard
zero_km = df['karkard'].str.contains('صفر کیلومتر', na=False)

df['karkard'] = df['karkard'].str.extract(r'([\d,]+)')[0]

df['karkard'] = (
    df['karkard']
    .str.replace(',', '', regex=False)
)

df['karkard'] = pd.to_numeric(df['karkard'], errors='coerce')

df.loc[zero_km, 'karkard'] = 0

#  تمیز کردن وضعیت بدنه
df['rang'] = (
    df['rang']
    .astype('string')
    .str.replace('وضعیت بدنه', '', regex=False)
    .str.replace(r'\s+', ' ', regex=True)
    .str.strip())

#rang badane
df = df.drop(columns=[
    'web_scraper_order',
    'price_2',
    'location_1',
    'web_scraper_start_url'
], errors='ignore')
df = df.dropna(subset=['price'])
df["rang_khodro"] = (
    df["rang_khodro"]
    .astype(str)
    .str.replace("رنگ بدنه", "", regex=False)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# اگر خالی ماند → نامشخص
df.loc[df["rang_khodro"].isin(["", "nan", "None"]), "rang_khodro"] = "نامشخص"


# print(df[['price', 'karkard', 'rang']].head(10))

# outliers
def outliers(df, column):

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outlier_rows = df[
        (df[column] < lower) |
        (df[column] > upper)
    ]

    print(f'{column} outliers:')
    print(outlier_rows[[column]])

    clean_df = df[
        (df[column] >= lower) &
        (df[column] <= upper)
    ].copy()

    return clean_df

df=df[df["price"] > 300_000_000]

#Model


numeric_features = [
    'karkard',
    'year'
]

categorical_features = [
    'model',
    'title',
    'rang',
    'rang_khodro'
]
X=df[numeric_features+categorical_features]
Y=df['price']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', MinMaxScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'),
         categorical_features)
    ]
)




X_train,X_test,y_train,y_test=train_test_split(X,Y,test_size=0.2,random_state=10)

X_train_scaled=preprocessor.fit_transform(X_train)
X_test_scaled=preprocessor.transform(X_test)

model=LinearRegression()

model.fit(X_train_scaled,y_train)

y_pred=model.predict(X_test_scaled) #evaluation
print(y_pred)


#Evaluation
MAE=mean_absolute_error(y_test,y_pred)
MSE=mean_squared_error(y_test,y_pred)
RMSE=np.sqrt(mean_squared_error(y_test,y_pred))
print('MAE:',round(MAE,2))
print('MSE:',round(MSE,2))
print('RMSE:',round(RMSE,2))

#Residual Plot

# test_residual=y_test-y_pred
# # sn.scatterplot(X_test_scaled,y_test)
# plt.axhline(y=0,color='k',linestyle='--')
# plt.savefig("plot2.png", dpi=300, bbox_inches="tight")
# plt.close()


#Test with new data
# Test with new data

new_data = pd.DataFrame([{
    'karkard': 100000,
    'year': 1398,
    'model': 'تیپ 5',
    'title': 'پژو، 206',
    'rang': 'بدون رنگ',
    'rang_khodro': 'سفید'
}])


new_data_scaled = preprocessor.transform(new_data)

print(model.predict(new_data_scaled))

# # Final Model
# X_final_scaled = preprocessor.fit_transform(X)
#
# final_model = LinearRegression()
# final_model.fit(X_final_scaled, Y)
# feature_names = preprocessor.get_feature_names_out()
# #
# #
# # #Coef
# # coef = pd.DataFrame({
# #     'Feature': feature_names,
# #     'Coefficient': final_model.coef_
# # })
# #
# # print(coef)
# # from joblib import dump, load
# #
# # Save model and preprocessor
# dump(final_model, 'Bama_Model_Final.joblib')
# dump(preprocessor, 'Bama_Preprocessor_Final.joblib')

print('Model Saved Successfully!')