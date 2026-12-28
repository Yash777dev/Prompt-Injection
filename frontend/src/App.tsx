import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { AppLayout } from './layouts/AppLayout';
import Dashboard from './pages/Dashboard';
import AnalyzeInput from './pages/AnalyzeInput';
import Findings from './pages/Findings';
import Mitigation from './pages/Mitigation';
import AgentPlayground from './pages/AgentPlayground';
import EvaluationLab from './pages/EvaluationLab';
import TestCorpus from './pages/TestCorpus';
import Research from './pages/Research';
import Collections from './pages/Collections';
import Triggers from './pages/Triggers';
import './index.css';

function App() {
  return (
    <BrowserRouter>
      <AppLayout>
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/analyze" element={<AnalyzeInput />} />
          <Route path="/collections" element={<Collections />} />
          <Route path="/triggers" element={<Triggers />} />
          <Route path="/findings" element={<Findings />} />
          <Route path="/mitigation" element={<Mitigation />} />
          <Route path="/agent" element={<AgentPlayground />} />
          <Route path="/eval" element={<EvaluationLab />} />
          <Route path="/corpus" element={<TestCorpus />} />
          <Route path="/research" element={<Research />} />
        </Routes>
      </AppLayout>
    </BrowserRouter>
  );
}

export default App;
