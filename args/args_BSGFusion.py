class args():
	
	# data train set path
	ir_path = '/root/bjp/Datasets/MSRS/train/ir'
	vi_path = '/root/bjp/Datasets/MSRS/train/vi'
	patch_size = 128
	
	model_save_path = "./checkpoint"
	use_gpu_number = '0'
	middle_channel = 48

	epochs = 100
	optim_step = 25  
	patch_size = 128

	batch_size = 4 
	init_lr = 1e-4
	use_gpu = True
	optim_gamma = 0.5
	weight_decay = 0