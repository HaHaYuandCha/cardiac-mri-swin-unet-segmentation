# 心脏MRI的分割：Swin-Unet
- *参考代码来自论文:[《Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation》](https://arxiv.org/abs/2105.05537)*
- *源码来自仓库:[Swin-Unet](https://github.com/HuCaoFighting/Swin-Unet)*

## 1. 下载预训练swin transformer模型(Swin-T)
* [Swin-T预训练模型](https://drive.google.com/drive/folders/1UC3XOoezeum0uck4KBVGa8osahs6rKUY?usp=sharing) ：放入"pretrained_ckpt/"路径下

## 2. 准备数据

- **本案例数据来源于公开数据集（[MICCAI 2020心脏公开挑战赛](https://www.ub.edu/mnms/) ）**

- **已依照格式进行了引用**

  **本案例已经对上述数据集进行了预处理，储存于"dataset/"文件夹内，参考结构如下：**
  
  ```bash
  dataset
  ├──internal_dataset
  |  ├──A0S9V9_0_2.npz
  |  └──*.npz
  └──external_dataset
     ├──A1K2P5_11_4.npz
     └──*.npz
  ```

​		internal_dataset子文件内包含训练数据、验证数据以及内部测试数据，external_dataset子文件包含外部测试集。按照一定比例对internal_dataset文件内的数据进行划分得到相应的数据集。

## 3. Train/Test

在进行训练之前，请先运行lists.py文件生成对应txt文件

```python
python lists.py
#生成的文件可在lists/lists_Synapse文件夹下查看
```

在数据集上运行训练脚本。使用的批量大小为 24。如果您没有足够的 GPU 内存，可以将 bacth 大小减小到 12 或 6 以节省内存。

- **Train**

可以直接通过运行train.py进行训练：

```python
python train.py
```

同样可以使用自定义参数进行训练：

```bash
sh train.sh or python train.py --dataset Synapse --cfg configs/swin_tiny_patch4_window7_224_lite.yaml --root_path your DATA_DIR --max_epochs 150 --output_dir your OUT_DIR  --img_size 224 --base_lr 0.05 --batch_size 24
```

- **Test** 

可以直接通过运行test.py进行测试：

```python
python test.py
```

同样可以使用自定义参数进行测试：

```bash
sh test.sh or python test.py --dataset Synapse --cfg configs/swin_tiny_patch4_window7_224_lite.yaml --is_saveni --volume_path your DATA_DIR --output_dir your OUT_DIR --max_epoch 150 --base_lr 0.05 --img_size 224 --batch_size 24
```

## 4. 文件夹介绍

```bash
./configs							*部分模型文件、预训练模型
./dataset							*数据
./data_processing					*数据处理代码
./lists								*数据集文件，自动生成
./networks							*网络结构文件
./output							*保存输出结果，训练模型，自动生成
./test_log							*过程信息，自动生成
```

## 5. Reference

* [TransUnet](https://github.com/Beckschen/TransUNet)
* [SwinTransformer](https://github.com/microsoft/Swin-Transformer)
* [Swin-Unet](https://github.com/HuCaoFighting/Swin-Unet)

[1] Campello V M, Gkontra P, Izquierdo C, et al. Multi-centre, multi-vendor and multi-disease cardiac segmentation: the M&Ms challenge. IEEE Transactions on Medical Imaging, 2021, 40(12): 3543-3554.

