using Microsoft.ML.Data;

namespace HeartDiseasePredictor.Web.Models;

public class HeartDiseasePrediction
{
    [ColumnName("PredictedLabel")]
    public bool HasHeartDisease { get; set; }

    public float Probability { get; set; }

    public float Score { get; set; }
}
