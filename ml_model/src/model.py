import numpy as np
import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt
from loggger import get_logger
from tensorflow.keras import layers,models
from sklearn.model_selection import train_test_split
logg=get_logger(__name__)

data=pd.read_parquet("ml_model/data/scaled_data_minimal2.parquet")
x=data.iloc[:,:-1]
y=data.iloc[:,-1]

x_train,x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
model=models.Sequential([
    layers.Input((17,)),
    layers.Dense(256,activation="relu"),
    layers.Dense(128,activation="relu"),
    layers.Dense(64,activation="relu"),
    layers.Dense(32,activation="relu"),
    layers.Dense(1,activation="sigmoid"),


])
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy","Precision","Recall"]

)
model.fit(
    x_train, y_train,
    validation_split=0.2,
    epochs=10,
    batch_size=1024,
    verbose=2   # prints per epoch summary only, not per step
)

model.save("ml_model\\models\\ddos_neural.h5")

# print(len(x_train))
# print(len(x_test))
# for i in range (0,len(data),5000),col in enumerate(data.select_dtypes(include=['float64']).columns):
#     data[col] = data[col].astype('float32')

# # print(type(data["Label"]))
# print(data.dtypes.value_counts())


# model=tf.Keras.Sequential(
#     tf.layers.add
# )

# sb.boxplot(data=data)
# plt.show()








