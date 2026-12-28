#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# # Import Python packages

# In[47]:


import pandas as pd
import numpy as np
from sklearn.svm import SVR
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


# In[48]:


from sklearn.neural_network import MLPRegressor


# # Make dataset

# In[49]:


pd_train = pd.read_csv("data/data_all_strain-controlled.csv") #,nrows=100000)#Change this path to your own path 
pd_train.head()


# In[50]:


pd_train.drop(columns=['Unnamed: 5'],inplace=True)
pd_train


# In[51]:


pd_train.shape


# In[52]:


pd_train['Nf(label)'].value_counts()


# In[53]:


pd_train.info()


# # Read csv files

# In[54]:


csv_path = 'data/All data_Strain/'#Change this path to your own path


# In[55]:


csv_files = pd_train['load'].values
csv_files[:5]


# In[56]:


one_df = pd.read_csv(csv_path+csv_files[10],header=None)
one_df.head()


# In[57]:


pd.read_csv(csv_path+'E355-20-14-0.0036-0.0061.csv',header=None).iloc[:,:2]


# In[58]:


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

# In[59]:


csv_value_array = np.array(value_list)
csv_value_array.shape


# In[60]:


flatten_value_list = [item.flatten() for item in  value_list]
flatten_value_list[0].shape


# In[61]:


one_df.plot()


# # Data processing pipline

# In[62]:


pd_train.head()


# In[63]:


# Filter out columns of non object type
num_cols = pd_train.select_dtypes(exclude=['object']).columns.tolist()[:-1]

print("Non-object columns:", num_cols)


# In[64]:


num_si_step = ('si', SimpleImputer(strategy='median'))
num_ss_step = ('ss', StandardScaler()) #Normalization of mean standard deviation
num_steps = [num_si_step, num_ss_step]

num_pipe = Pipeline(num_steps)
num_transformers = [('num', num_pipe, num_cols)]

ct = ColumnTransformer(transformers=num_transformers)

x_all = ct.fit_transform(pd_train)
x_all.shape


# In[65]:


x_all[:5]


# In[66]:


y_all = pd_train['Nf(label)'].values
y_all.shape,y_all[:10]


# In[67]:


dim_num = x_all.shape[-1]
dim_num


# In[68]:


combined_data = np.hstack((flatten_value_list, x_all))


# In[69]:


combined_data


# # Divide the dataset and test set

# In[70]:


from sklearn.model_selection import train_test_split

# x_all_new, csv_value_array, y_all are 3 NumPy arrays
x_train, x_test, y_train, y_test,csv_files_train, csv_files_test = train_test_split(combined_data, y_all, csv_files, test_size=0.2, random_state=42)
# The dataset was randomly divided into training and testing sets with a ratio of 8:2, which may lead to slight variations in the results for each model.
print("The size of the training set：", x_train.shape[0])
print("The size of the test set：", x_test.shape[0])
x_train.shape, x_test.shape, y_train.shape, y_test.shape


# # Machine Learning methods
#    

# 1.SVM

# In[81]:


svm_model = SVR()
svm_model.fit(x_train, y_train)
y_pred_svm_test = svm_model.predict(x_test)
y_pred_svm_train = svm_model.predict(x_train)


# In[83]:


r2_score(y_test, y_pred_svm_test)


# In[73]:


mean_absolute_error(y_test, y_pred_svm_test)


# In[74]:


mean_squared_error(y_test, y_pred_svm_test)


# 2.Random Forest

# In[85]:


rf_model = RandomForestRegressor()
rf_model.fit(x_train, y_train)
y_pred_rf_test = rf_model.predict(x_test)
y_pred_rf_train = rf_model.predict(x_train)


# In[86]:


r2_score(y_test, y_pred_rf_test)


# In[87]:


mean_absolute_error(y_test, y_pred_rf_test)


# In[88]:


mean_squared_error(y_test, y_pred_rf_test)


# In[98]:


import csv
data_to_write2 = np.column_stack((y_pred_rf_test, y_test))#Change this line to decide which information you want to write in the CSV file
csv_filename = "RF_predictions_and_labels_test.csv"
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





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




