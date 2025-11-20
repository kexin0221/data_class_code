import numpy as np
import matplotlib.pyplot as plt
import time

# """"""""""""""""""""""""""""""""""""""""""""
# Function: load_dataset
# Description: loading raw data
# Return:　data_set (storing raw data, the type is ndarray with M*2)
# """"""""""""""""""""""""""""""""""""""""""""
def load_dataset(filename, splitchar="\t"):
    data_set = []
    with open(filename) as f:
        for line in f.readlines():
            line_1 = line.strip().split(splitchar) #去除每行首尾空白并用分隔符分割
            line_1 = line_1[0:2] #只取前两列(假设数据是二维的)
            line_2 = list(map(float, line_1)) #将字符串转换为浮点数
            data_set.append(line_2)
        data_set = np.array(data_set)
    return data_set


# """"""""""""""""""""""""""""""""""""""""""""""""
# Function: dist_euclid
# Description: calculate the euclidean distance between vec1(multiple vector k*2) and vec2(single vector 1*2)
# Return:　the distance with cluster centers(k*2) and single raw data (1*2)---> k*2
# “”“”“”“”“”“”“”“”“”“”“”“”“”“”“”“”“”“”“”“”“”“”“”“”
def dist_euclid(vec1, vec2):
    return np.sqrt(np.sum(np.power(vec1 - vec2, 2), axis=1))

#初始化聚类中心
def init_centroids(data_set, k):
    dim_col = np.shape(data_set)[1] #获取数据集的列数(维度)
    centroids = np.zeros((k, dim_col)) #初始化聚类中心
    for i in range(dim_col): #对每一维，在该维的最小最大值范围内随机生成k个值
        min_col = np.min(data_set[:, i])
        max_col = np.max(data_set[:, i])
        range_col = max_col - min_col
        #组合成k个中心点
        centroids[:, i] = min_col + range_col * np.random.rand(k)
    return centroids

#Kmeans聚类算法核心逻辑
def k_means(data_set, centroids):
    dim_row = np.shape(data_set)[0]
    num_centroids = np.shape(centroids)[0]
    centroids_index = np.zeros((dim_row, 2))
    iter_num = 0 #迭代次数
    iter_flag = True #迭代标志
    while iter_flag:
        iter_flag = False
        for i in range(dim_row):
            #对每个数据点，计算它与所有中心点的距离
            dist_temp = dist_euclid(centroids, data_set[i, :])
            #找出最近的中心点
            min_dist_index = np.argsort(dist_temp)
            #如果分配发生变化，设置iter_flag为True
            if centroids_index[i, 0] != min_dist_index[0]:
                iter_flag = True
            #记录每个点的所属簇和最小距离
            centroids_index[i, :] = min_dist_index[0], np.min(dist_temp)
        #更新每个点的中心点为该簇所有点的均值
        for j in range(num_centroids):
            centroids[j, :] = np.mean(data_set[np.nonzero(centroids_index[:, 0] == j)[0]], axis=0)
        iter_num += 1
    #当所有点的簇分配不再变化时，退出循环
    return centroids_index, centroids, iter_num

#结果可视化
def plot_cluster_picture(data_set, centroids_index, centroids, iter_num):
    num_centroids = np.shape(centroids)[0]
    fig = plt.figure()
    color = ['blue', 'green', 'yellow', 'purple', 'orange', 'black', 'brown']
    ax = fig.add_subplot(111)
    for i in range(num_centroids):
        data_set_cluster = data_set[np.nonzero(centroids_index[:, 0] == i)[0]]
        # markerStyle = scatterMarkers[i % len(scatterMarkers)]
        color_style = color[i % len(color)]
        ax.scatter(data_set_cluster[:, 0], data_set_cluster[:, 1], c=color_style, s=30)
        ax.scatter(centroids[i, 0], centroids[i, 1], marker="+", c="red", s=100)
    plt.title("k-means Cluster\n(iteration is {0})".format(iter_num))


def main():
    data_set = load_dataset("flame_cluster=2.txt", splitchar="\t")
    centroids = init_centroids(data_set, 3)
    centroids_index, centroids, iter_num = k_means(data_set, centroids)
    # print(np.shape(data_set))
    # print(type(data_set))
    # print(iter_num)
    plot_cluster_picture(data_set, centroids_index, centroids, iter_num)

if __name__ == "__main__":
    start = time.process_time()
    main()
    end = time.process_time()
    print("finish all in %6.3f" % (end - start))
    plt.show()

