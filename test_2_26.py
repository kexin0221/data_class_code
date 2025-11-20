import numpy as np #numpy注于数值计算，适合处理数值型数据，特别是矩阵运算
arr = np.array([1,2,3,4,5])
print("NumPy Array:", arr)
print("Shape:", arr.shape)
print("Type:", arr.dtype)
print("Element at index 2:", arr[2])
arr_squared = arr ** 2
print("Squared Array:", arr_squared)


import pandas as pd #pandas注于数据处理，适合处理非数值型数据，特别是表格型数据
data = {'Name': ['Alice', 'Bob', 'Charlie'],
        'Age': [25, 30, 35],
        'City': ['New York', 'San Francisco', 'Los Angeles']}

df = pd.DataFrame(data)
# 显示DataFrame
print("Pandas DataFrame:")
print(df)
# 获取列
print("\nColumn 'Name':")
print(df['Name'])
# 描述性统计
print("\nDescriptive Statistics:")
print(df.describe())


matrix_a = np.array([[1,2],[3,4]])
matrix_b = np.array([[5,6],[7,8]])
#矩阵乘法
result_matrix = np.dot(matrix_a, matrix_b)
print("\nMatrix Multiplication Result:")
print(result_matrix)
#矩阵转置
transposed_matrix_a = np.transpose(matrix_a)
print("\nTransposed Matrix:")
print(transposed_matrix_a)


# 创建一个数组
data_array = np.array([1, 2, 3, 4, 5])
# 计算平均值、标准差和总和
mean_value = np.mean(data_array)
std_deviation = np.std(data_array)
sum_value = np.sum(data_array)
print("\nMean:", mean_value)
print("Standard Deviation:", std_deviation)
print("Sum:", sum_value)


import pandas as pd
# 创建含有缺失值的DataFrame
data = {'Name': ['Alice', 'Bob', 'Charlie'],
        'Age': [25, None, 35],
        'City': ['New York', 'San Francisco', 'Los Angeles']}
df = pd.DataFrame(data)
# 查找并处理缺失值
df_cleaned = df.dropna()
print("\nOriginal DataFrame:")
print(df)
print("\nCleaned DataFrame:")
print(df_cleaned)