import os
import json
import glob
import matplotlib.pyplot as plt

def model_comparison_plotter(result_dir = "results"):
    model_list = ["SVM", "CNN", "RNN", "LSTM"]
    per_class_list = [500, 1000, 1500, 2000, 2500, 3000, 3500]
    results = {
        model : {
            "accuracy" : {},
            "map3" : {}
        }
        for model in model_list
    }
    
    file_list = []
    for model in ["svm", "cnn", "rnn", "lstm"]:
        file_list.extend(
            glob.glob(
                os.path.join(result_dir, "**", f"{model}_n*.json"),
                recursive = True
            )
        )
    print(f"\nNum Files Found: {len(file_list)}")
    
    for file in file_list:
        try:
            with open(file, "r") as curr_file:
                curr_data = json.load(curr_file)
            if "val" not in curr_data:
                continue
            file_name = os.path.basename(file).lower()
            
            if file_name.startswith("svm_"):
                model = "SVM"
            elif file_name.startswith("cnn_"):
                model = "CNN"
            elif file_name.startswith("lstm_"):
                model = "LSTM"
            elif file_name.startswith("rnn_"):
                model = "RNN"
            else:
                continue
            
            per_class = curr_data.get("per_class")
            if per_class not in per_class_list:
                continue
            curr_accuracy = curr_data["val"].get("accuracy")
            curr_map3 = curr_data["val"].get("map3")
            
            if curr_accuracy is not None:
                last_accuracy = results[model]["accuracy"].get(per_class, 0)
                results[model]["accuracy"][per_class] = max(last_accuracy, curr_accuracy)
            if curr_map3 is not None:
                last_map3 = results[model]["map3"].get(per_class, 0)
                results[model]["map3"][per_class] = max(last_map3, curr_map3)
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            continue
        
    def plot_model_comparison(value_type, title, axis_title):
        plt.figure(figsize = (10, 6))
        
        for model in model_list:
            per_class_values = [results[model][value_type].get(p_c, float("nan")) for p_c in per_class_list]
            plt.plot(
                per_class_list,
                per_class_values,
                label = model,
                linewidth = 2,
                markersize = 10,
                marker = "o"
            )
        
        plt.title(title)
        plt.xlabel("Samples per Class")
        plt.xticks(per_class_list)
        plt.xlim(350, 3650)
        plt.ylabel(axis_title)
        plt.ylim(0.0, 1.0)
        plt.margins(y = 0.05)
        plt.grid(True, alpha = 0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()
        
    plot_model_comparison("accuracy", "Best Validation Accuracy vs. Samples per Class, by Model", "Validation Accuracy")
    plot_model_comparison("map3", "Best Validation MAP@3 Score vs. Samples per Class, by Model", "Validation MAP@3")
    
if __name__ == "__main__":
    model_comparison_plotter("results")