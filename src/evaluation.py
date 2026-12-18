from sklearn.metrics import(
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(y_test,y_pred):
    accuracy = accuracy_score(y_test,y_pred)
    precision = precision_score(y_test,y_pred)
    recall = recall_score(y_test,y_pred)
    f1score = f1_score(y_test,y_pred)



    print("Accuracy : ",round(accuracy,4))
    print("Precision: ",round(precision,4))
    print("Recall: ",round(recall,4))
    print("F1 Score: ",round(f1score,4))


    print("\nClassification Report: ")
    print(classification_report(y_test,y_pred))
    print("\nConfusion_Matrix: ")
    print(confusion_matrix(y_test,y_pred))



    return{
        "Accuracy ":accuracy,
        "Precision ":precision,
        "Recall ":recall,
        "F1 Score":f1score
        
    }