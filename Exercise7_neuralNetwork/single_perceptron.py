class Perceptron:
    def __init__(self, input_size):
        self.weights = [0] * input_size
        self.bias = -0.8 # 把偏置项改成-0.8

    """
    sum(x * w for x, w in zip(input_vec, self.weights)) 是一个生成器表达式，
    用于计算输入向量 input_vec 和权重向量 self.weights 的元素对应相乘后的总和。

    让我们对该表达式进行分解和解释：
    
    zip(input_vec, self.weights): 这将把输入向量 input_vec 和权重向量 self.weights 的对应元素进行配对，生成一个迭代器。
    (x * w for x, w in zip(input_vec, self.weights)): 这是一个生成器表达式，它会遍历 zip 函数生成的配对元素，并计算每对元素的乘积 x * w。
    生成器表达式会依次产生这些乘积值。
    sum(...): sum 函数会对生成器表达式生成的值进行求和，得到它们的总和。
    因此，sum(x * w for x, w in zip(input_vec, self.weights)) 的结果是输入向量 input_vec 和权重向量 self.weights 的对应元素相乘后的总和。
    """

    def predict(self, input_vec):
        # 计算激活值：输入向量与权重的点积加上偏置
        activation = sum(x * w for x, w in zip(input_vec, self.weights)) + self.bias
        # 如果激活值大于等于0，返回1，否则返回0
        return 1 if activation >= 0 else 0

    def train(self, input_data, labels, epochs, learning_rate):
        # 遍历指定的训练轮数
        for _ in range(epochs):
            # 遍历训练数据和标签
            for input_vec, label in zip(input_data, labels):
                # 使用当前权重和偏置进行预测
                prediction = self.predict(input_vec)
                # 根据预测结果更新权重和偏置
                self.update_weights(input_vec, label, prediction, learning_rate)

    def update_weights(self, input_vec, label, prediction, learning_rate):
        # 计算预测值与真实值之间的误差
        delta = label - prediction
        # 更新权重：权重 = 原权重 + 学习率 * 误差 * 输入值
        self.weights = [w + learning_rate * delta * x for x, w in zip(input_vec, self.weights)]
        # 更新偏置：偏置 = 原偏置 + 学习率 * 误差
        self.bias += learning_rate * delta


# 训练数据
input_data = [[0, 0], [0, 1], [1, 0], [1, 1]]
labels = [0, 0, 0, 1]

# 创建感知机对象
perceptron = Perceptron(input_size=2)

# 训练感知机
perceptron.train(input_data, labels, epochs=10, learning_rate=0.1)

# 测试感知机
test_data = [[0, 0], [0, 1], [1, 0], [1, 1]]
for data in test_data:
    prediction = perceptron.predict(data)
    print(f"Input: {data} Prediction: {prediction}")