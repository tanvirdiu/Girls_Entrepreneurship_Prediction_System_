import { motion } from "framer-motion";
import axios from "axios";
import { useState } from "react";

export default function App() {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const runPrediction = async () => {
    setLoading(true);

    const payload = {
      Age: 2,
      Education: 1,
      Startup_Challenges: 3,
      Legal_Problems: 2,
      Business_Advantage: 3,
      Startup_Reason: 1,
      Info_Source: 1,
      Previous_Job: 2,
      Business_Premises: 1,
      Business_Field: 3,
      Tech_Usage: 1,
      Startup_Financing: 2,
      Loan_Problems: 1,
      Growth_Problems: 3,
      Family_Support: 3,
      Risk_Taking: 3,
      Plan_Growth: 1
    };

    const res = await axios.post(
      "http://127.0.0.1:8000/predict",
      payload
    );

    setResult(res.data);
    setLoading(false);
  };

  return (
    <div className="page">
      <motion.div
        className="card"
        initial={{ opacity: 0, y: 40 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8 }}
      >
        <h1>Girls Entrepreneurship Prediction</h1>

        <motion.button
          whileHover={{ scale: 1.06 }}
          whileTap={{ scale: 0.95 }}
          onClick={runPrediction}
        >
          {loading ? "Predicting..." : "Run Prediction"}
        </motion.button>

        {result && (
          <motion.div
            className="result"
            initial={{ opacity: 0, scale: 0.9 }}
            animate={{ opacity: 1, scale: 1 }}
          >
            <h3>{result.label}</h3>
            <p>{result.probability}% confidence</p>
          </motion.div>
        )}
      </motion.div>
    </div>
  );
}
