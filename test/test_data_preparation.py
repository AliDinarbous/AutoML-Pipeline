import sys
sys.path.append("automl")

from automl import data_retrive as dr
from automl import data_preparation as dp
if __name__ == '__main__':
    df = dr.load_data('data_A')
    data = dp.data_preparation(df, "X")
    print(data.y_train.shape)
    print(data.x_train.shape)

