
import onnx
import onnx_tool
modelpath = 'simple_dnn.onnx'
model = onnx.load_model(modelpath)
onnx_tool.model_shape_regress(model, None, saveshapesmodel='resnet50_shapes.onnx')  # pass ONNX.ModelProto