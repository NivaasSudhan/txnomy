import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { Toaster } from '@/components/ui/toaster'
import BatchList from '@/pages/BatchList'
import BatchDetail from '@/pages/BatchDetail'

function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-background">
        <Routes>
          <Route path="/" element={<Navigate to="/batches" replace />} />
          <Route path="/batches" element={<BatchList />} />
          <Route path="/batches/:batchId" element={<BatchDetail />} />
        </Routes>
        <Toaster />
      </div>
    </BrowserRouter>
  )
}

export default App

