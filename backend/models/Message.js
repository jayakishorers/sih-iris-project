import mongoose from 'mongoose';

const messageSchema = new mongoose.Schema({
  senderId: {
    type: String,
    required: true
  },
  senderEmail: {
    type: String,
    required: true
  },
  senderName: {
    type: String,
    required: true
  },
  receiverId: {
    type: String,
    default: 'admin'
  },
  receiverEmail: {
    type: String,
    default: '123@gmail.com'
  },
  subject: {
    type: String,
    required: true,
    trim: true
  },
  message: {
    type: String,
    required: true,
    trim: true
  },
  priority: {
    type: String,
    enum: ['low', 'medium', 'high'],
    default: 'medium'
  },
  status: {
    type: String,
    enum: ['pending', 'in-progress', 'resolved', 'closed'],
    default: 'pending'
  },
  category: {
    type: String,
    enum: ['general', 'claim', 'policy', 'billing', 'technical'],
    default: 'general'
  },
  isRead: {
    type: Boolean,
    default: false
  },
  response: {
    message: String,
    respondedAt: Date,
    respondedBy: String
  },
  createdAt: {
    type: Date,
    default: Date.now
  },
  updatedAt: {
    type: Date,
    default: Date.now
  }
}, {
  timestamps: true
});

// Add indexes for better performance
messageSchema.index({ senderId: 1, createdAt: -1 });
messageSchema.index({ receiverId: 1, status: 1 });
messageSchema.index({ isRead: 1, createdAt: -1 });

const Message = mongoose.model('Message', messageSchema);

export default Message;