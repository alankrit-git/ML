namespace HeartDiseasePredictor.Web.Models;

public class PredictResponse
{
    public bool HasHeartDisease { get; set; }

    public float Probability { get; set; }

    public string RiskLevel { get; set; } = string.Empty;
}
