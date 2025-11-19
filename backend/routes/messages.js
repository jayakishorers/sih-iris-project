import express from 'express';
import mongoose from 'mongoose';
import Message from '../models/message.js';
import auth from '../middleware/auth.js';

const router = express.Router();

// Get all messages (Admin only)
router.get('/admin', auth, async (req, res) => {
  try {
    const messages = await Message.find()
      .sort({ createdAt: -1 })
      .limit(100);
    
    res.json(messages);
  } catch (error) {
    console.error('Get Messages Error:', error);
    res.status(500).json({ message: 'Server error' });
  }
});

// Get messages for a specific user
router.get('/user/:userId', auth, async (req, res) => {
  try {
    const { userId } = req.params;
    const messages = await Message.find({ senderId: userId })
      .sort({ createdAt: -1 });
    
    res.json(messages);
  } catch (error) {
    console.error('Get User Messages Error:', error);
    res.status(500).json({ message: 'Server error' });
  }
});

// Create new message
router.post('/', auth, async (req, res) => {
  try {
    const { subject, message, priority, category, senderName, senderEmail } = req.body;
    
    const newMessage = new Message({
      senderId: req.user.userId,
      senderEmail: senderEmail,
      senderName: senderName,
      subject,
      message,
      priority: priority || 'medium',
      category: category || 'general'
    });

    await newMessage.save();
    res.status(201).json({
      message: 'Message sent successfully',
      data: newMessage
    });
  } catch (error) {
    console.error('Create Message Error:', error);
    res.status(500).json({ message: 'Server error' });
  }
});

// Update message status (Admin only)
router.patch('/:messageId/status', auth, async (req, res) => {
  try {
    const { messageId } = req.params;
    const { status } = req.body;
    
    if (!mongoose.Types.ObjectId.isValid(messageId)) {
      return res.status(400).json({ message: 'Invalid message ID' });
    }
    
    const updatedMessage = await Message.findByIdAndUpdate(
      messageId,
      { status, updatedAt: new Date() },
      { new: true }
    );

    if (!updatedMessage) {
      return res.status(404).json({ message: 'Message not found' });
    }

    res.json(updatedMessage);
  } catch (error) {
    console.error('Update Message Status Error:', error);
    res.status(500).json({ message: 'Server error' });
  }
});

// Mark message as read
router.patch('/:messageId/read', auth, async (req, res) => {
  try {
    const { messageId } = req.params;
    
    if (!mongoose.Types.ObjectId.isValid(messageId)) {
      return res.status(400).json({ message: 'Invalid message ID' });
    }
    
    const updatedMessage = await Message.findByIdAndUpdate(
      messageId,
      { isRead: true, updatedAt: new Date() },
      { new: true }
    );

    if (!updatedMessage) {
      return res.status(404).json({ message: 'Message not found' });
    }

    res.json(updatedMessage);
  } catch (error) {
    console.error('Mark Read Error:', error);
    res.status(500).json({ message: 'Server error' });
  }
});

// Respond to message (Admin only)
router.post('/:messageId/respond', auth, async (req, res) => {
  try {
    const { messageId } = req.params;
    const { responseMessage } = req.body;
    
    console.log('Respond request:', { messageId, responseMessage, userId: req.user.userId });
    
    if (!mongoose.Types.ObjectId.isValid(messageId)) {
      return res.status(400).json({ message: 'Invalid message ID' });
    }
    
    if (!responseMessage || responseMessage.trim() === '') {
      return res.status(400).json({ message: 'Response message is required' });
    }
    
    const updatedMessage = await Message.findByIdAndUpdate(
      messageId,
      {
        response: {
          message: responseMessage,
          respondedAt: new Date(),
          respondedBy: req.user.userId
        },
        status: 'resolved',
        updatedAt: new Date()
      },
      { new: true }
    );

    if (!updatedMessage) {
      return res.status(404).json({ message: 'Message not found' });
    }

    console.log('Response saved successfully:', updatedMessage.response);
    res.json(updatedMessage);
  } catch (error) {
    console.error('Respond Message Error:', error);
    res.status(500).json({ message: 'Server error' });
  }
});

// Delete message
router.delete('/:messageId', auth, async (req, res) => {
  try {
    const { messageId } = req.params;
    
    if (!mongoose.Types.ObjectId.isValid(messageId)) {
      return res.status(400).json({ message: 'Invalid message ID' });
    }
    
    const deletedMessage = await Message.findByIdAndDelete(messageId);
    
    if (!deletedMessage) {
      return res.status(404).json({ message: 'Message not found' });
    }

    res.json({ message: 'Message deleted successfully' });
  } catch (error) {
    console.error('Delete Message Error:', error);
    res.status(500).json({ message: 'Server error' });
  }
});

export default router;