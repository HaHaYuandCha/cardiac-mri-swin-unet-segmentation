import os,random
def write_name(dir_path, file_path):
    #npz文件路径
    all_path=os.path.join(dir_path,"internal_dataset")
    out_path=os.path.join(dir_path,"external_dataset")
    files = [x[:-4] for x in os.listdir(all_path)]
    out_file = [x[:-4] for x in os.listdir(out_path)]

    #txt文件路径
    if not os.path.exists(file_path):
        os.makedirs(file_path)

    #定义数据储存位置
    train_path=os.path.join(file_path,"train.txt")
    val_path=os.path.join(file_path,"val.txt")
    test_in_path=os.path.join(file_path,"internal_test.txt")
    test_out_path = os.path.join(file_path, "external_test.txt")

    train_file= open(train_path, 'w')
    val_file=open(val_path,"w")
    test_in_file=open(test_in_path, 'w')
    test_out_file=open(test_out_path,"w")

    #随机取数据
    tes_in_list=random.sample(files,895)
    val_list=random.sample(list(set(files)-set(tes_in_list)),419)
    tra_list=list(set(files)-set(tes_in_list)-set(val_list))

    #保存数据
    strs="\n"
    train_file.write(strs.join(tra_list))
    val_file.write(strs.join(val_list))
    test_in_file.write(strs.join(tes_in_list))
    test_out_file.write(strs.join(out_file))


    val_file.close()
    train_file.close()
    test_in_file.close()
    test_out_file.close()


write_name('dataset', './lists/lists_Synapse')

