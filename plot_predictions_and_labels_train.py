import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("predictions_and_labels_train-LSTM.csv")

plt.loglog(10**df['Label'],10**df['Prediction'],'.')
#plt.plot(test_loss_list, label = 'test_loss')
plt.xlabel('Measured')
plt.ylabel('Estimated')
# plt.ylim([0.5, 1])
plt.legend(loc='upper right')
#plt.savefig("lossvalue",dpi=1200)
plt.show()
