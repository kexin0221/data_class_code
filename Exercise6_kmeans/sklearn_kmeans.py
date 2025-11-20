############################################################
#
#以下是采用sklearn中自带的库来进行Kmeans聚类
#
###########################################################

from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

k=3
iris=load_iris()
t=type(iris)
X=[x[0] for x in iris.data]
Y=[x[1] for x in iris.data]

km=KMeans(n_clusters=k,init="k-means++",max_iter=30)
km.fit(iris.data)

centroids=km.cluster_centers_
y_kmeans=km.predict(iris.data)
fig=plt.figure(figsize=(6,6))

left,width=0.12,0.77
bottom,height=0.11,0.4
bottom_h=bottom+height+0.1
rect_line1=[left,bottom,width,height]
rect_line2=[left,bottom_h,width,height]
axbelow=plt.axes(rect_line1)
axupper=plt.axes(rect_line2)
axupper.scatter(X[:50],Y[:50],color="red",marker="o",label="setosa",s=40)
axupper.scatter(X[50:100],Y[50:100],color="blue",marker="x",label="versicolor",s=40)
axupper.scatter(X[100:150],Y[100:150],color="green",marker="+",label="virginica",s=40)
axbelow.scatter(X,Y,c=y_kmeans,s=50,cmap="viridis")
axbelow.scatter(centroids[:,0],centroids[:,1],c="black",s=100,alpha=0.5)
plt.legend(loc=2)

plt.show()