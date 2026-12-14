import numpy as np
import cv2
import glob

def npz():
    #原图像路径
    gt_path = r'./dataset/camus256/train_ann'
    img_path = r'./dataset/camus256/train_img'
    #项目中存放训练所用的npz文件路径
    path = r'./dataset/Synapse/train_npz/'
    for i in range(len(glob.glob(gt_path+'/*'))):
        #读入图像
        img_names=glob.glob(img_path+'/*')
        gt_names=glob.glob(gt_path+'/*')
        image = cv2.imread(img_names[i])
        image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        #读入标签
        label =cv2.imread(gt_names[i])

        #将非目标像素设置为0
		#保存npz
        np.savez(path+str(i),image=image,label=label)
        print('------------',i)

    # 加载npz文件
    # dataset = np.load(r'G:\dataset\Unet\Swin-Unet-ori\dataset\Synapse\train_npz\0.npz', allow_pickle=True)
    # image, label = dataset['image'], dataset['label']

    print('ok')

def write_name():
    #npz文件路径
    files = glob.glob(r'dataset\\Synapse\\test_vol_h5\\*.npz')
    #txt文件路径
    f = open(r'lists\lists_Synapse\test_vol.txt','w')
    for i in files:
        name = i.split('\\')[-1]
        name = name[:-4]+'\n'
        f.write(name)

def load_check():
    path = r'C:/Users/Administrator/Desktop/cof/Swin-Unet-main/dataset/Synapse/train_npz/'
    # path3 = r'C:/Users/Administrator/Desktop/cof/Swin-Unet-main/dataset/Synapse/test_vol_h5/'
    data = np.load(path+'0_0.npz')
    image, label = data['image'], data['label']
    print(image.shape,label.shape)

def de():
    img=cv2.imread(r'C:\\Users\\Administrator\\Desktop\\cof\\Swin-Unet-main\\dataset\\camus256\\train_ann\\patient0001_2CH_ES_gt.png')
    print(img.shape)

if __name__ == '__main__':
    # npz()   
    write_name()
    # load_check()
    # de()