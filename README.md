<h2>TensorFlow-FlexUNet-Image-Segmentation-Coronary-Artery-Disease-ARCADE (2025/11/28)</h2>

Toshiyuki Arai<br>
Software Laboratory antillia.com<br>
<br>
This is the second experiment of Image Segmentation for <b>Coronary Artery Disease ARCADE</b> Singleclass based on 
our <a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet</a>
 (<b>TensorFlow Flexible UNet Image Segmentation Model for Multiclass</b>)
, and a 512x512 pixels PNG 
<a href="https://drive.google.com/file/d/1VH1JqB5fR7NsYvEl8aFfOE4Jqq0TKVA6/view?usp=sharing">
<b>ARCADE-PNG-Stenosis-ImageMask-Dataset.zip (Restricted)</b></a>
which was derived by us from <br><br>
<a href="https://zenodo.org/records/7981245"> ARCADE: Automatic Region-based Coronary Artery Disease diagnostics using x-ray angiography imagEs Dataset Phase 1
</a>
<br><br>
Please see also the first experiment 
<a href="https://github.com/sarah-antillia/Tensorflow-Image-Segmentation-Pre-Augmented-Coronary-Artery-Disease">
Tensorflow-Image-Segmentation-Pre-Augmented-Coronary-Artery-Disease</a>.
<br><br>
As demonstrated in <a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-STARE-Retinal-Vessel">TensorFlow-FlexUNet-Image-Segmentation-STARE-Retinal-Vessel</a>, 
our Multiclass TensorFlowFlexUNet, which uses categorized masks, can also be applied to single-class image segmentation models. This is because it inherently treats the background as one category and your single-class mask data as a second category. In essence, 
your single-class segmentation model will operate with two categorized classes within our Multiclass UNet framework.
<br><br>
<hr>
<b>Actual Image Segmentation for Images of 512x512 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained on our dataset appear similar to the ground 
truth masks.<br>
<b>rgb_map (Stenosis:red)</b><br>    

<br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/images/17.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/masks/17.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test_output/17.png" width="320" height="auto"></td>
</tr>
</tr>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/images/383.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/masks/383.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test_output/383.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/images/569.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/masks/569.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test_output/569.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
1 Dataset Citation
</h3>
The dataset used here was derived from <br><br>
 
<a href="https://zenodo.org/records/7981245">
 ARCADE: Automatic Region-based Coronary Artery Disease diagnostics using x-ray angiography imagEs Dataset Phase 1
</a>
<br>
<br>
Maxim Popov, Akmaral Am anturdieva, Nuren Zhaksylyk, Alsabir Alkanov, Adilbek Saniyazbekov,<br>
Temirgali Aimyshev, Eldar Ismailov, Ablay Bulegenov, Alexey Kolesnikov, Aizhan Kulanbayeva,<br>
Arystan Kuzhukeyev, Orazbek Sakhov,Almat Kalzhanov, Nurzhan Temenov, Siamac Fazli1<br>
<br>
<br>
<b>Description</b><br>
ARCADE: Automatic Region-based Coronary Artery Disease diagnostics using x-ray angiography imagEs 
Dataset Phase 1 consists of two datasets of XCA images for each of two tasks of ARCADE challenge. 
<br>
The first task includes in total 1200 coronary vessel tree images, which are divided into train(1000) 
and validation(200) groups, images for training are followed with annotations, 
depicting the division of a heart into 26 different regions based on the Syntax Score methodology[1].<br>
 Similarly, the second task includes a different set of 1200 images with same train-val division proportion 
 with annotated regions containing atherosclerotic plaques. <br>
 This dataset, carefully annotated by medical experts, enables scientists to actively contribute 
 towards the advancement of an automated risk assessment system for patients with CAD. 
<br><br>
<b>DOI</b><br>
https://doi.org/10.5281/zenodo.7981245
<br>
<br>
<h3>
2 Stenosis ImageMask Dataset
</h3>
<h4>2.1 Download PNG ImageMask Dagtaset</h4>
 If you would like to train this Stenosis Segmentation model by yourself,
 please download <a href="https://drive.google.com/file/d/1VH1JqB5fR7NsYvEl8aFfOE4Jqq0TKVA6/view?usp=sharing">
 <b>ARCADE-PNG-Stenosis-ImageMask-Dataset.zip (Restricted)</b></a>
on the google drive, expand the downloaded, and put it under dataset folder to be:
<pre>
./dataset
└─Stenosis
    ├─test
    │  ├─images
    │  └─masks
    ├─train
    │  ├─images
    │  └─masks
    └─valid
        ├─images
        └─masks
</pre>
<b>Stenosis Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/Stenosis/Stenosis_Statistics.png" width="512" height="auto"><br>
<br>
As shown above, the number of images of train and valid datasets is large enough to use for a training set of our segmentation model.
<br><br>
<h4>2.2 PNG ImageMask Dataset Derivation</h4>
The folder structure of 
<a href="https://zenodo.org/records/7981245"> ARCADE: Automatic Region-based Coronary Artery Disease diagnostics using x-ray angiography imagEs Dataset Phase 1
</a>
 is the following
 dataset is the following.<br>
<pre>
./stenosis_dataset
├─sten_train
│  ├─annotations
│  │   └─sten_train.json
│  └─images
         ├─1.png
 ...
         └─1000.png
└─sten_val
    ├─annotations
    │   └─sten_val.json
    └─images
         ├─1.png
 ...
         └─200.png
</pre>
We used the following 2 Python scripts to generate our PNG dataset from <b>sten_train</b> dataset.
<ul>
<li><a href="./generator/PNGImageMaskDatasetGenerator.py">PNGImageMaskDatasetGenerator.py</a></li>
<li><a href="./generator/split_png_master.py">split_png_master.py</a></li>
</ul>
To address the problem of the limited number of images of the <b>sten_train</b>,  
we expanded the original train data by five times using the offline augmentation tool PNGImageMaskDatasetGenerator.py.
<br>
<br>
<h4>2.3 ImageMask Dataset Sample</h4>
<b>Train_images_sample</b><br>
<img src="./projects/TensorFlowFlexUNet/Stenosis/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train_masks_sample</b><br>
<img src="./projects/TensorFlowFlexUNet/Stenosis/asset/train_masks_sample.png" width="1024" height="auto">
<br>
<br>
<h3>
3 Train TensorFlowFlexUNet Model
</h3>
 We trained Stenosis TensorFlowFlexUNet Model by using the following
<a href="./projects/TensorFlowFlexUNet/Stenosis/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/Stenosis, and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
, which simply runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>

<b>Model parameters</b><br>
Defined a small <b>base_filters = 16</b> and large <b>base_kernels = (7,7)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet.py</a> 
and a large num_layers (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
image_width    = 512
image_height   = 512
image_channels = 3

num_classes    = 2

base_filters   = 16
base_kernels   = (7,7)
num_layers     = 8
dropout_rate   = 0.04
dilation       = (1,1)

</pre>

<b>Learning rate</b><br>
Defined a very small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>

<b>Online augmentation</b><br>
Disabled our online augmentation.  
<pre>
[model]
model         = "TensorFlowFlexUNet"
generator     = False
</pre>

<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and <a href="./src/dice_coef_multiclass.py">"dice_coef_multiclass"</a>.<br>
You may specify other loss and metrics function names.<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b>Learning rate reducer callback</b><br>
Enabled learing_rate_reducer callback, and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.5
reducer_patience   = 4
</pre>

<b>Early stopping callback</b><br>
Enabled early stopping callback with patience parameter.
<pre>
[train]
patience      = 10
</pre>

<b>RGB Color map</b><br>
rgb color map dict for Stenosis 1+1 classes.
<pre>
[mask]
mask_datatype    = "categorized"
mask_file_format = ".png"
;                   Stenosis:red
rgb_map = {(0,0,0):0,(255,0,0):1,}    
</pre>

<b>Epoch change inference callback</b><br>
Enabled <a href="./src/EpochChangeInferencer.py">epoch_change_infer callback (EpochChangeInferencer.py)</a></b>.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
num_infer_images         = 6
</pre>

By using this callback, on every epoch_change, the inference procedure can be called
 for 6 images in <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> <br> 

<b>Epoch_change_inference output at starting (epoch 1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/Stenosis/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at middlepoint (epoch 30,31,32)</b><br>
<img src="./projects/TensorFlowFlexUNet/Stenosis/asset/epoch_change_infer_at_middlepoint.png" width="1024" height="auto"><br>
<br>

<b>Epoch_change_inference output at ending (epoch 61,62,63)</b><br>
<img src="./projects/TensorFlowFlexUNet/Stenosis/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>
<br>


In this experiment, the training process was stopped at epoch 63 by EarlyStoppingCallback.<br><br>
<img src="./projects/TensorFlowFlexUNet/Stenosis/asset/train_console_output_at_epoch63.png" width="880" height="auto"><br>
<br>

<a href="./projects/TensorFlowFlexUNet/Stenosis/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Stenosis/eval/train_metrics.png" width="520" height="auto"><br>

<br>
<a href="./projects/TensorFlowFlexUNet/Stenosis/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Stenosis/eval/train_losses.png" width="520" height="auto"><br>
<br>
<h3>
4 Evaluation
</h3>
Please move to a <b>./projects/TensorFlowFlexUNet/Stenosis</b> folder,
and run the following bat file to evaluate TensorFlowUNet model for Stenosis.<br>
<pre>
./2.evaluate.bat
</pre>
This bat file simply runs the following command.
<pre>
python ../../../src/TensorFlowFlexUNetEvaluator.py ./train_eval_infer.config
</pre>

Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/Stenosis/asset/evaluate_console_output_at_epoch63.png" width="880" height="auto">
<br><br>Image-Segmentation-Stenosis

<a href="./projects/TensorFlowFlexUNet/Stenosis/evaluation.csv">evaluation.csv</a><br>

The loss (categorical_crossentropy) to this Stenosis/test was very low, and dice_coef_multiclass very high as shown below.
<br>
<pre>
categorical_crossentropy,0.0081
dice_coef_multiclass,0.9957
</pre>
<br>
<h3>
5 Inference
</h3>
Please move to a <b>./projects/TensorFlowFlexUNet/Stenosis</b> folder
, and run the following bat file to infer segmentation regions for images by the Trained-TensorFlowFlexUNet model for Stenosis.<br>
<pre>
./3.infer.bat
</pre>
This simply runs the following command.
<pre>
python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Stenosis/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/Stenosis/asset/mini_test_masks.png" width="1024" height="auto"><br>

<hr>
<b>Inferred test masks</b><br>
 
<img src="./projects/TensorFlowFlexUNet/Stenosis/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks for Images of 512x512 pixels </b><br>
<b>rgb_map (Stenosis:red)</b><br>    

<table>
<tr>
<th>Image</th>
<th>Mask (ground_truth)</th>
<th>Inferred-mask</th>
</tr>

<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/images/12.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/masks/12.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test_output/12.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/images/86.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/masks/86.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test_output/86.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/images/346.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/masks/346.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test_output/346.png" width="320" height="auto"></td>
</tr>


<tr>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/images/383.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/masks/383.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test_output/383.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/images/569.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/masks/569.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test_output/569.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/images/705.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test/masks/705.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Stenosis/mini_test_output/705.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>

<h3>
References
</h3>
<b>1.Dataset for Automatic Region-based Coronary Artery Disease Diagnostics Using X-Ray Angiography Images</b><br>
Popov, M., Amanturdieva, A., Zhaksylyk, N. et al.<br>
Sci Data 11, 20 (2024). https://doi.org/10.1038/s41597-023-02871-z
<br>
<a href="https://www.nature.com/articles/s41597-023-02871-z">
https://www.nature.com/articles/s41597-023-02871-z
</a>
<br>
<br>
<b>2. Official Page for ARCADE challenge for MICCAI Conference</b><br>
<a href="https://github.com/cmctec/ARCADE">https://github.com/cmctec/ARCADE</a>
<br>
<br>
<b>3. ARCADE: Automatic Region-based Coronary Artery Disease diagnostics using x-ray angiography imagEs Dataset Phase 1
</b><br>
Maxim Popov, Akmaral Am anturdieva, Nuren Zhaksylyk, Alsabir Alkanov, Adilbek Saniyazbekov,<br>
Temirgali Aimyshev, Eldar Ismailov, Ablay Bulegenov, Alexey Kolesnikov, Aizhan Kulanbayeva,<br>
Arystan Kuzhukeyev, Orazbek Sakhov,Almat Kalzhanov, Nurzhan Temenov, Siamac Fazli1<br>
<a href="https://zenodo.org/records/7981245">https://zenodo.org/records/7981245</a>
<br>
<br>
<b>4. Enhanced coronary artery segmentation and stenosis detection: Leveraging novel deep learning techniques</b><br>
Abu Jaffor Morshedul Abedin, Rusab Sarmun, Adam Mushtak, Mohamed Sultan Bin Mohamed Ali, <br>
Anwarul Hasan, Ponnuthurai Nagaratnam Suganthan, Muhammad E.H. Chowdhury<br>
<a href="https://www.sciencedirect.com/science/article/pii/S1746809425005348">
https://www.sciencedirect.com/science/article/pii/S1746809425005348
</a>
<br>
<br>

<b>5. Tensorflow-Image-Segmentation-Pre-Augmented-Coronary-Artery-Disease</b><br>
Toshiyuki Arai antillia.com <br>
<a href="https://github.com/sarah-antillia/Tensorflow-Image-Segmentation-Pre-Augmented-Coronary-Artery-Disease">
https://github.com/sarah-antillia/Tensorflow-Image-Segmentation-Pre-Augmented-Coronary-Artery-Disease
</a>
<br>
<br>
<b>6. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai antillia.com <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model
</a>
<br>
<br>
