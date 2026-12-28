#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# # Import Python packages

# In[1]:


import pandas as pd
import numpy as np

#import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import roc_auc_score
from sklearn import metrics
from sklearn.metrics import roc_auc_score
from sklearn import metrics
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

import torch
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch import nn
from torch.nn import  functional as F


# In[2]:


from sklearn.neural_network import MLPRegressor


# # Make dataset

# In[4]:


pd_train = pd.read_csv("data/data_all_strain-controlled.csv") #,nrows=100000)#Change this path to your own path 
pd_train.head()


# In[5]:


pd_train.drop(columns=['Unnamed: 5'],inplace=True)
pd_train


# In[6]:


pd_train.shape


# In[7]:


pd_train['Nf(label)'].value_counts()


# In[8]:


pd_train.info()


# # Read csv files

# In[9]:


csv_path = 'data/All data_Strain/'#Change this path to your own path


# In[10]:


csv_files = pd_train['load'].values
csv_files[:5]


# In[11]:


one_df = pd.read_csv(csv_path+csv_files[10],header=None)
one_df.head()


# In[12]:


pd.read_csv(csv_path+'E355-20-14-0.0036-0.0061.csv',header=None).iloc[:,:2]


# In[13]:


value_list = []
for i in range(len(csv_files)):
    try:
      # print(csv_files[i])
      one_df = pd.read_csv(csv_path+csv_files[i],header=None).iloc[:,:2]
      value_list.append(one_df.values)
      print(one_df.shape)
    except:
      print(csv_path+csv_files[i] , 'no here ')


# # Merge into a large array

# In[14]:


csv_value_array = np.array(value_list)
csv_value_array.shape


# In[15]:


flatten_value_list = [item.flatten() for item in  value_list]
flatten_value_list[0].shape


# In[16]:


one_df.plot()


# # Data processing pipline

# In[17]:


pd_train.head()


# In[18]:


# Filter out columns of non object type
num_cols = pd_train.select_dtypes(exclude=['object']).columns.tolist()[:-1]

print("Non-object columns:", num_cols)


# In[19]:


num_si_step = ('si', SimpleImputer(strategy='median'))
num_ss_step = ('ss', StandardScaler()) #Normalization of mean standard deviation
num_steps = [num_si_step, num_ss_step]

num_pipe = Pipeline(num_steps)
num_transformers = [('num', num_pipe, num_cols)]

ct = ColumnTransformer(transformers=num_transformers)

x_all = ct.fit_transform(pd_train)
x_all.shape


# In[20]:


x_all[:5]


# In[21]:


y_all = pd_train['Nf(label)'].values
y_all.shape,y_all[:10]


# In[22]:


dim_num = x_all.shape[-1]
dim_num


# # Divide the dataset and test set

# In[23]:


from sklearn.model_selection import train_test_split

# x_all_new, csv_value_array, y_all are 3 NumPy arrays
x_train, x_test, csv_value_train, csv_value_test, y_train, y_test,csv_files_train, csv_files_test = train_test_split(x_all, csv_value_array, y_all,csv_files, test_size=0.2, random_state=42)
# The dataset was randomly divided into training and testing sets with a ratio of 8:2, which may lead to slight variations in the results for each model.
print("The size of the training set：", x_train.shape[0])
print("The size of the test set：", x_test.shape[0])
x_train.shape, x_test.shape, csv_value_train.shape, csv_value_test.shape, y_train.shape, y_test.shape


# # Pytorch dataset dataloader
#    
#   Prepare Dataset

# In[24]:


x_train, x_test, csv_value_train, csv_value_test, y_train, y_test


# In[25]:


from torch.utils.data import TensorDataset

train_ds = TensorDataset(torch.tensor(x_train).float(),torch.tensor(csv_value_train).float(), torch.tensor(y_train).float().unsqueeze(1))
test_ds = TensorDataset(torch.tensor(x_test).float(),torch.tensor(csv_value_test).float(), torch.tensor(y_test).float().unsqueeze(1))


# In[26]:


len(train_ds), len(test_ds)


# # Prepare dataloader

# In[27]:


batch_size = 31
train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False)


# In[28]:


train_dl


# # Check shape of the input data

# In[29]:


for b_x, b_x_csv,b_y in test_dl:
  print(b_x.shape)
  print(b_x_csv.shape)
  print(b_y.shape)
  break


# In[30]:


b_y


# # Prepare for training

# In[31]:


def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X,x_csv, y) in enumerate(dataloader):
        X, x_csv,y = X.to(device), x_csv.to(device), y.to(device)

        # Compute prediction error
        pred = model(X,x_csv)
        loss = loss_fn(pred, y)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 5 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for (X,x_csv, y) in dataloader:
            X, x_csv,y = X.to(device), x_csv.to(device), y.to(device)

            pred = model(X,x_csv)
            test_loss += loss_fn(pred, y).item()
    test_loss /= num_batches
    print(f"Avg loss: {test_loss:>8f} \n")
    return test_loss


# In[32]:


# Get cpu or gpu device for training.
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using {device} device")


# # Build model
#   structural data part

# In[33]:


class DNNModel(nn.Module):
    def __init__(self,):
        super().__init__()
        self.nor = nn.BatchNorm1d(dim_num)
        self.lin1 = nn.Linear(dim_num,200)
        self.lin2 = nn.Linear(200,100)
        self.lin3 = nn.Linear(100,100)
        #self.out = nn.Linear(10, 1)
        self.flatten = nn.Flatten()

    def forward(self, x):

        x= F.relu(self.lin1(x))
        x= F.relu(self.lin2(x))
        x= F.relu(self.lin3(x))
        # x = self.out(x)

        return x
dnn_block = DNNModel().to(device)

dnn_block(b_x.to(device)).shape


# CNN part

# In[34]:


class CNNModel(nn.Module):
    def __init__(self,):
        super().__init__()
        self.nor = nn.BatchNorm1d(dim_num)
        self.cnn1 = nn.Conv1d(241, 50, 1)
        self.flatten = nn.Flatten()
        self.lin1 = nn.Linear(100,100)
        # self.lin2 = nn.Linear(10,1)


    def forward(self, x):
        # x = self.flatten(x)
        x= F.relu(self.cnn1(x))
        x = self.flatten(x)
        x= self.lin1(x)

        return x
cnn_block = CNNModel().to(device)

cnn_block(b_x_csv.to(device)).shape


# Merge models

# In[35]:


class bigModel(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.strct_block = dnn_block
        #self.lstm_block = lstm_block
        #self.f_block = f_block
        self.cnn_block = cnn_block

        self.flatten = nn.Flatten()
        self.att = nn.TransformerEncoderLayer(100,2)

        self.lin1 = nn.Linear(200, 100)
        self.lin2 = nn.Linear(100, 100)
        self.out = nn.Linear(100, 1)
    def forward(self, b_x, b_x_csv):
        x_strct = self.strct_block(b_x)
        #x_lstm = self.lstm_block(b_x_csv)
        #x_f = self.f_block(b_x_csv)
        x_cnn = self.cnn_block(b_x_csv)
        x = torch.stack((x_strct, x_cnn), dim=1)
        print(x.shape)
        #x = self.att(x)
        x = self.flatten(x)
        print(x.shape)
        x = F.relu(self.lin1(x))
        #x = torch.cat((x, x_f), dim=1)
        #print(x.shape)
        x = F.relu(self.lin2(x))
        x = self.out(x)
        return x

big_model = bigModel().to(device)
big_model(b_x.to(device), b_x_csv.to(device)).shape


# Loss function and optimizer

# In[36]:


loss_fn = nn.MSELoss()
optimizer = torch.optim.AdamW(big_model.parameters(), lr=1e-3)


# Training and testing

# In[37]:


# Initialize Best Test Loss
best_test_loss = float('inf')

epochs = 3000
train_loss_list = []
test_loss_list = []

for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(train_dl, big_model, loss_fn, optimizer)
    train_loss = test(train_dl, big_model, loss_fn)
    test_loss = test(test_dl, big_model, loss_fn)

    train_loss_list.append(train_loss)
    test_loss_list.append(test_loss)

    # Save Best Model Weights
    if test_loss < best_test_loss:
        best_test_loss = test_loss
        torch.save(big_model.state_dict(), 'best_model_weights_CNN.pth')
        print(f"Best model saved! loss is {best_test_loss}")

print("Done!")

# Load Best Model Weights
best_model = big_model
best_model.load_state_dict(torch.load('best_model_weights_CNN.pth'))
best_model.eval()  # Set the model to evaluation mode and disable the impact of Dropout and Batch Normalization


##############################################################################


import torch
import onnx

# Load the best trained model
best_model = big_model
best_model.load_state_dict(
    torch.load(
        'best_model_weights_CNN.pth',
        map_location=device
    )
)

best_model.eval()

# Create dummy inputs using your training data shapes
dummy_structural = torch.randn(
    1, x_train.shape[1],
    dtype=torch.float32
).to(device)

dummy_sequence = torch.randn(
    1,
    csv_value_train.shape[1],
    csv_value_train.shape[2],
    dtype=torch.float32
).to(device)

# Export to ONNX
onnx_filename = "best_model_CNN.onnx"

torch.onnx.export(
    best_model,
    (dummy_structural, dummy_sequence),
    onnx_filename,
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=[
        "structural_features",
        "strain_sequence"
    ],
    output_names=["predicted_Nf"],
    dynamic_axes={
        "structural_features": {0: "batch_size"},
        "strain_sequence": {0: "batch_size"},
        "predicted_Nf": {0: "batch_size"}
    },
    dynamo=False
)

# Validate ONNX model
onnx_model = onnx.load(onnx_filename)
onnx.checker.check_model(onnx_model)

print("ONNX model successfully exported!")
print("Saved as:", onnx_filename)


##############################################################################

# In[38]:


plt.plot(train_loss_list, label='train_loss')
plt.plot(test_loss_list, label = 'test_loss')
plt.xlabel('Epoch')
plt.ylabel('Loss Value')
# plt.ylim([0.5, 1])
plt.legend(loc='upper right')
plt.savefig("lossvalue",dpi=1200)
plt.show()


# In[43]:


predict_list = []
label_list = []
#Change the "test_dl" to "train_dl" to see the result of the training set
for (X,x_csv, y) in test_dl:
    X, x_csv,y = X.to(device), x_csv.to(device), y.to(device)

    predict_score = big_model(X,x_csv)

    # predict_score = best_model(x)
    predict_list.append(predict_score.flatten().detach().cpu().numpy().flatten())
    label_list.append(y.flatten().detach().cpu().numpy())

predict_array = np.hstack(predict_list)
label_array = np.hstack(label_list)
#predict_array[:5],label_array[:5]

data_to_write2 = np.column_stack((predict_array, label_array))


# In[44]:


r2_score(label_array, predict_array)


# In[45]:


mean_absolute_error(label_array, predict_array)


# In[46]:


mean_squared_error(label_array, predict_array)


# In[47]:


import csv


# In[48]:


data_to_write2 = np.column_stack((predict_array, label_array, csv_files_test))#Change this line to decide which information you want to write in the CSV file
csv_filename = "predictions_and_labels_train-CNN.csv"
with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)

    # Write title line
    writer.writerow(['Prediction', 'Label','csvfile'])

    # Write data to CSV file
    for row in data_to_write2:
        writer.writerow(row)


# In[ ]:





# In[ ]:





# In[ ]:




