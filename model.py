from deepforest import main, get_data
from deepforest.visualize import plot_results

model = main.deepforest()
model.load_model(model_name="weecology/deepforest-tree", revision="main")

for idx, row in testi.iterrows():
    predicted_path =  f"barranquilla_remote_sensing/{idx}_predicted.png"
    sample_image_path = get_data( row["image"])
    boxes = model.predict_image(path=sample_image_path)
    testi.at[idx, "predicted"] = predicted_path
    testi.at[idx, "n_trees"] = len(boxes)
    # Save bounding boxes as string (optional)
    testi.at[idx, "boxes"] = boxes.to_json() 
    print(f"Predicción de {idx} realizada")
    if idx%100 == 0:
        print(f"Predicciones de {idx} fotos realizadas")
        # for every 100 testi, save the dataframe
        testi.to_csv(f"images_{ciudad}.csv", index=False)
    time.sleep(0.05)  # Sleep for 1 second to avoid hitting the API too hard